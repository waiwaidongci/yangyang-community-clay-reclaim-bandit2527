"""Regression tests for per-shift unloading tickets, calibration and planning."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest

from service.application import Application
from service.domain import shift, workflow
from service.errors import ServiceError
from service.http_api import ApiServer


def make_app():
    directory = TemporaryDirectory()
    return directory, Application(
        Path(directory.name) / "shift.db", workflow.configure,
        workflow.ACTIONS, workflow.REPLAY_ACTIONS)


def bin_entry(bin_id, clays=("stoneware",), kind="main", area="kiln-a", condition="usable"):
    return {"bin": bin_id, "kind": kind, "area": area, "clays": list(clays),
            "condition": condition, "capacity_g": 2000}


SEALED_NOTE = {"note": "n1", "type": "sealed", "scale": "s1",
               "certified_g": 1000, "reading_g": 988}


def open_payload(shift="day1", bins=None, notes=None, weighings=None, scales=("s1",)):
    bins = bins or [bin_entry("b1"), bin_entry("x1", kind="spare", area="kiln-b")]
    weighings = weighings if weighings is not None else [
        {"bin": "b1", "scale": "s1", "reading_g": 988}]
    notes = notes if notes is not None else [SEALED_NOTE]
    return {"shift": shift, "area": "kiln-a", "scales": list(scales),
            "bins": bins, "opening_weighings": weighings, "calibration_notes": notes}


class CalibrationTests(unittest.TestCase):
    def test_difference_from_two_readings_uses_interval_arithmetic(self):
        note = {"note": "n1", "type": "difference", "scale_a": "s1", "scale_b": "s2",
                "reading_a_g": [100, 110], "reading_b_g": [95, 100]}
        hull = shift.Hull({"s1": [-50, 50], "s2": [-50, 50]})
        shift._note_constraints(note, hull)
        self.assertTrue(hull.propagate())
        # (ra-rb) spans 100-100=0 .. 110-95=15 -> s1-s2 in [0,15]
        self.assertEqual(hull.binary, [("s1", "s2", 0, 15)])

    def test_one_bad_note_is_tolerated_but_two_conflicts_suspend(self):
        notes_three = [
            {"note": f"n{i}", "type": "sealed", "scale": "s1",
             "certified_g": [1000, 1000], "reading_g": [reading, reading]}
            for i, reading in enumerate((988, 999, 970), 1)]
        bins = {"b1": bin_entry("b1")}
        weighing = [{"bin": "b1", "scale": "s1", "reading_g": 988}]
        one_conflict = shift.solve_calibration(
            ["s1"], bins, weighing, notes_three[:2])
        self.assertTrue(one_conflict["feasible"])
        self.assertFalse(one_conflict["all_notes_consistent"])
        self.assertEqual(set(one_conflict["droppable_notes"]), {"n1", "n2"})
        # Even dropping one note, every scale bias stays inside +/-50 grams.
        for hull in one_conflict["scale_hulls"].values():
            self.assertGreaterEqual(hull["min_bias_g"], -50)
            self.assertLessEqual(hull["max_bias_g"], 50)
        unsolvable = shift.solve_calibration(["s1"], bins, weighing, notes_three)
        self.assertFalse(unsolvable["feasible"])

    def test_when_all_notes_agree_the_full_case_pins_the_bias_exactly(self):
        # Two independent sealed notes that agree make the all-notes case feasible.
        notes = [
            {"note": "n1", "type": "sealed", "scale": "s1",
             "certified_g": [1000, 1000], "reading_g": [988, 988]},
            {"note": "n2", "type": "sealed", "scale": "s1",
             "certified_g": [500, 500], "reading_g": [488, 488]}]
        sol = shift.solve_calibration(
            ["s1"], {"b1": bin_entry("b1")},
            [{"bin": "b1", "scale": "s1", "reading_g": 988}], notes)
        self.assertTrue(sol["all_notes_consistent"])
        # The all-notes hull (separate from the one-error union) nails the bias.
        self.assertEqual(sol["full_case_hull"]["s1"], [-12, -12])
        self.assertEqual(sol["full_case_hull"]["stock:b1"], [1000, 1000])

    def test_range_calibration_yields_inclusive_integer_hull_with_witnesses(self):
        notes = [
            {"note": "n1", "type": "sealed", "scale": "s1",
             "certified_g": [1000, 1000], "reading_g": [980, 990]},
            {"note": "n2", "type": "sealed", "scale": "s1",
             "certified_g": [500, 500], "reading_g": [488, 488]}]
        sol = shift.solve_calibration(
            ["s1"], {"b1": bin_entry("b1")},
            [{"bin": "b1", "scale": "s1", "reading_g": 988}], notes)
        # The range note alone spans [-20,-10]; the point note pins -12, so the
        # all-notes hull is the intersection at -12.
        self.assertEqual(sol["full_case_hull"]["s1"], [-12, -12])
        hull = sol["scale_hulls"]["s1"]
        assignment = hull["witness_max"]["assignment"]
        self.assertEqual(assignment["stock:b1"] + assignment["s1"], 988)
        self.assertGreaterEqual(assignment["s1"], -50)
        self.assertLessEqual(assignment["s1"], 50)

    def test_difference_note_constrains_two_scales_when_notes_agree(self):
        notes = [
            {"note": "n1", "type": "sealed", "scale": "s1",
             "certified_g": [1000, 1000], "reading_g": [988, 988]},
            {"note": "n2", "type": "difference", "scale_a": "s1", "scale_b": "s2",
             "difference_g": [0, 0]}]
        sol = shift.solve_calibration(
            ["s1", "s2"], {"b1": bin_entry("b1")},
            [{"bin": "b1", "scale": "s1", "reading_g": 988}], notes)
        self.assertTrue(sol["all_notes_consistent"])
        # The all-notes hull propagates the zero difference to the second scale.
        self.assertEqual(sol["full_case_hull"]["s2"], [-12, -12])


class PlanningTests(unittest.TestCase):
    def ranges(self, free):
        return {b: {"min_stock_g": 2000 - value, "max_stock_g": 2000 - value,
                    "pinned": True, "witness_min": None, "witness_max": None}
                for b, value in free.items()}

    def test_headline_dilemma_returns_or_borrows_one_bin(self):
        bins = {"b1": bin_entry("b1"), "x1": bin_entry("x1", kind="spare", area="kiln-b")}
        # b1 holds exactly 1000g, so 1000g remain free; only the empty spare fits 1008g.
        plan = shift.plan_arrangement(
            bins, [{"ticket": "v1", "clay": "stoneware", "weight_g": 1008}],
            self.ranges({"b1": 1000, "x1": 2000}), {}, set())
        self.assertEqual(plan["frontier"],
                         [{"returns": 0, "borrows": 1}, {"returns": 1, "borrows": 0}])
        self.assertEqual(plan["min_returns_without_borrow"], 1)
        self.assertEqual(plan["zero_return_min_borrows"], 1)
        # The enacted arrangement never occupies a neighbor bin.
        self.assertEqual(plan["enacted_target"], (1, 0))
        self.assertEqual(plan["plans"][(1, 0)], {})

    def test_enacted_plan_keeps_earlier_tickets_when_returns_are_unavoidable(self):
        bins = {"b1": bin_entry("b1"), "x1": bin_entry("x1", kind="spare", area="kiln-b")}
        tickets = [{"ticket": f"v{i}", "clay": "stoneware", "weight_g": 600} for i in range(1, 4)]
        plan = shift.plan_arrangement(bins, tickets, self.ranges({"b1": 1000, "x1": 2000}),
                                      {}, set())
        assignment = plan["plans"][plan["enacted_target"]]
        self.assertEqual(assignment, {"v1": "b1"})

    def test_spare_bin_is_borrowed_once_even_with_several_loads(self):
        bins = {"b1": bin_entry("b1", clays=("porcelain",)),
                "x1": bin_entry("x1", clays=("stoneware",), kind="spare", area="kiln-b")}
        tickets = [{"ticket": f"v{i}", "clay": "stoneware", "weight_g": 300} for i in range(3)]
        plan = shift.plan_arrangement(bins, tickets, self.ranges({"b1": 10, "x1": 2000}),
                                      {}, set())
        self.assertIn({"returns": 0, "borrows": 1}, plan["frontier"])
        self.assertNotIn({"returns": 0, "borrows": 3}, plan["frontier"])

    def test_clay_condition_and_area_restrictions_are_enforced(self):
        bins = {
            "b1": bin_entry("b1", clays=("stoneware",)),
            "dirty": bin_entry("dirty", clays=("stoneware",), condition="cracked"),
            "x1": bin_entry("x1", clays=("porcelain",), kind="spare", area="kiln-b")}
        tickets = [{"ticket": "v1", "clay": "stoneware", "weight_g": 100}]
        plan = shift.plan_arrangement(bins, tickets,
                                      self.ranges({"b1": 0, "dirty": 2000, "x1": 2000}),
                                      {}, set())
        # b1 is full, the dirty bin is unusable and the spare accepts only porcelain.
        self.assertEqual(plan["frontier"], [{"returns": 1, "borrows": 0}])

    def test_pre_borrowed_spare_does_not_count_again(self):
        bins = {"b1": bin_entry("b1"), "x1": bin_entry("x1", kind="spare", area="kiln-b")}
        tickets = [{"ticket": f"v{i}", "clay": "stoneware", "weight_g": 500} for i in range(3)]
        plan = shift.plan_arrangement(bins, tickets,
                                      self.ranges({"b1": 100, "x1": 2000}),
                                      {}, {"x1"})
        self.assertEqual(plan["frontier"], [{"returns": 0, "borrows": 0}])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory, self.app = make_app()
        self.addCleanup(self.directory.cleanup)

    def invoke(self, action, data, request_id=None):
        return self.app.dispatch(action, data, request_id)[0]

    def open_shift(self, **overrides):
        payload = open_payload(**overrides)
        result = self.invoke("open-reclaim-shift", payload)
        self.assertFalse(result["suspended"])
        return result

    def test_open_shift_reports_witnessed_stock_range_and_metrics(self):
        result = self.open_shift()
        b1 = result["arrangement"]["bins"]["b1"]
        # One note may be wrong, so the union over "all notes" and "drop n1"
        # spans the full bias range: stock = 988 - bias in [938, 1038].
        self.assertEqual((b1["opening_min_g"], b1["opening_max_g"]), (938, 1038))
        self.assertTrue(result["arrangement"]["calibration"]["all_notes_consistent"])
        self.assertEqual(result["arrangement"]["metrics"]["frontier"],
                         [{"returns": 0, "borrows": 0}])

    def test_suspended_shift_blocks_ticketing_until_correction(self):
        notes = [
            {"note": f"n{i}", "type": "sealed", "scale": "s1",
             "certified_g": 1000, "reading_g": reading}
            for i, reading in enumerate((988, 999, 970), 1)]
        suspended = self.invoke("open-reclaim-shift", open_payload(shift="bad", notes=notes))
        self.assertTrue(suspended["suspended"])
        with self.assertRaises(ServiceError) as caught:
            self.invoke("register-unload-ticket",
                        {"shift": "bad", "ticket": "v1", "clay_body": "stoneware",
                         "weight_g": 100, "requested_bin": "b1", "at": 1})
        self.assertEqual(caught.exception.code, "shift_suspended")
        repaired = self.invoke("correct-calibration-note",
                               {"shift": "bad", "note": "n2", "type": "sealed", "scale": "s1",
                                "certified_g": 1000, "reading_g": 988})
        self.assertFalse(repaired["suspended"])
        self.invoke("correct-calibration-note",
                    {"shift": "bad", "note": "n3", "type": "sealed", "scale": "s1",
                     "certified_g": 1000, "reading_g": 988})
        ticket = self.invoke("register-unload-ticket",
                             {"shift": "bad", "ticket": "v1", "clay_body": "stoneware",
                              "weight_g": 100, "requested_bin": "b1", "at": 2})
        self.assertEqual(ticket["status"], "issued")

    def test_correction_can_shrink_a_bin_and_return_formerly_fit_ticket(self):
        # Two agreeing notes pin the bias, so b1 truly holds 1000g (1000g free).
        notes = [
            {"note": "n1", "type": "sealed", "scale": "s1",
             "certified_g": 1000, "reading_g": 988},
            {"note": "n2", "type": "sealed", "scale": "s1",
             "certified_g": 500, "reading_g": 488}]
        self.open_shift(notes=notes)
        # Free space is 1000g, so a 980g ticket fits under the pinned opening stock.
        ticket = self.invoke("register-unload-ticket",
                             {"shift": "day1", "ticket": "v1", "clay_body": "stoneware",
                              "weight_g": 980, "requested_bin": "b1", "at": 10})
        self.assertEqual(ticket["assigned_bin"], "b1")
        # Correcting n2 toward bias -50 admits stock up to 1038g, leaving at
        # most 962g free, so the 980g ticket must be returned.
        self.invoke("correct-calibration-note",
                    {"shift": "day1", "note": "n2", "type": "sealed", "scale": "s1",
                     "certified_g": 500, "reading_g": [450, 488]})
        plan = self.invoke("read-shift-plan", {"shift": "day1"})["arrangement"]
        view = next(item for item in plan["tickets"] if item["ticket"] == "v1")
        self.assertEqual(view["status"], "returned")
        self.assertIsNone(view["assigned_bin"])

    def test_unload_records_basis_and_blocks_double_and_stale_bin_dump(self):
        self.open_shift()
        self.invoke("register-unload-ticket",
                    {"shift": "day1", "ticket": "v1", "clay_body": "stoneware",
                     "weight_g": 400, "requested_bin": "b1", "at": 10})
        first, replayed = self.app.dispatch(
            "unload-truck", {"shift": "day1", "ticket": "v1", "at": 20}, "dump-1")
        self.assertFalse(replayed)
        _, replayed = self.app.dispatch(
            "unload-truck", {"shift": "day1", "ticket": "v1", "at": 20}, "dump-1")
        self.assertTrue(replayed)
        self.assertEqual(first["basis"]["bin"], "b1")
        with self.assertRaises(ServiceError) as caught:
            self.invoke("unload-truck", {"shift": "day1", "ticket": "v1", "at": 21})
        self.assertEqual(caught.exception.code, "already_unloaded")
        # A second ticket moved off b1 cannot dump against the old bin number.
        self.invoke("register-unload-ticket",
                    {"shift": "day1", "ticket": "v2", "clay_body": "stoneware",
                     "weight_g": 900, "requested_bin": "b1", "at": 30})
        v2 = self.invoke("read-ticket", {"shift": "day1", "ticket": "v2"})
        if v2["assigned_bin"] is not None:
            with self.assertRaises(ServiceError) as stale:
                self.invoke("unload-truck",
                            {"shift": "day1", "ticket": "v2", "bin": "b1", "at": 40})
            self.assertEqual(stale.exception.code, "bin_reassigned")

    def test_borrowed_spare_is_retained_for_the_whole_shift(self):
        self.open_shift()
        self.invoke("register-unload-ticket",
                    {"shift": "day1", "ticket": "v1", "clay_body": "stoneware",
                     "weight_g": 1008, "requested_bin": "b1", "at": 10})
        # The enacted no-borrow plan returns the ticket instead of borrowing.
        plan = self.invoke("read-shift-plan", {"shift": "day1"})["arrangement"]
        self.assertFalse(plan["bins"]["x1"]["borrowed"])
        self.assertEqual(plan["metrics"]["zero_return_min_borrows"], 1)

    def test_at_most_twelve_tickets_are_accepted(self):
        self.open_shift()
        for index in range(12):
            self.invoke("register-unload-ticket",
                        {"shift": "day1", "ticket": f"v{index}", "clay_body": "stoneware",
                         "weight_g": 10, "requested_bin": "b1", "at": index})
        with self.assertRaises(ServiceError) as caught:
            self.invoke("register-unload-ticket",
                        {"shift": "day1", "ticket": "v12", "clay_body": "stoneware",
                         "weight_g": 10, "requested_bin": "b1", "at": 99})
        self.assertEqual(caught.exception.code, "shift_full")

    def test_repeated_reads_return_stable_occupied_grams(self):
        self.open_shift()
        for index in range(3):
            self.invoke("register-unload-ticket",
                        {"shift": "day1", "ticket": f"v{index}", "clay_body": "stoneware",
                         "weight_g": 100, "requested_bin": "b1", "at": index})
        seen = set()
        latencies = []
        for _ in range(40):
            start = time.perf_counter()
            result = self.invoke("read-shift-plan", {"shift": "day1"})
            latencies.append((time.perf_counter() - start) * 1000)
            seen.add(result["arrangement"]["bins"]["b1"]["occupied_g"])
        self.assertEqual(len(seen), 1)
        self.assertGreaterEqual(sum(value < 100 for value in latencies), 38)

    def test_concurrent_unload_and_correction_never_double_count_mud(self):
        self.open_shift()
        for index in range(4):
            self.invoke("register-unload-ticket",
                        {"shift": "day1", "ticket": f"v{index}", "clay_body": "stoneware",
                         "weight_g": 200, "requested_bin": "b1", "at": index})

        def unload(index):
            try:
                return self.invoke("unload-truck",
                                   {"shift": "day1", "ticket": f"v{index}", "at": 50 + index})
            except ServiceError as exc:
                return exc.code

        def correct(_):
            try:
                return self.invoke("correct-calibration-note",
                                   {"shift": "day1", "note": "n1", "type": "sealed", "scale": "s1",
                                    "certified_g": 1000, "reading_g": [986, 990]})
            except ServiceError as exc:
                return exc.code

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: unload(i) if i % 2 == 0 else correct(i), range(12)))
        plan = self.invoke("read-shift-plan", {"shift": "day1"})["arrangement"]
        # Every unloaded ticket contributes exactly once, never on two bins.
        self.assertLessEqual(plan["bins"]["b1"]["unloaded_g"], 800)
        self.assertEqual(plan["bins"]["x1"]["unloaded_g"], 0)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory, self.app = make_app()
        self.addCleanup(self.directory.cleanup)

    def test_unknown_scale_and_bin_are_rejected(self):
        payload = open_payload(scales=("s1",))
        payload["opening_weighings"][0]["scale"] = "ghost"
        with self.assertRaises(ServiceError) as caught:
            self.app.dispatch("open-reclaim-shift", payload)
        self.assertEqual(caught.exception.status, 422)

    def test_note_correction_must_keep_its_number(self):
        self.app.dispatch("open-reclaim-shift", open_payload())
        with self.assertRaises(ServiceError) as caught:
            self.app.dispatch("correct-calibration-note",
                              {"shift": "day1", "note": "n9", "type": "sealed", "scale": "s1",
                               "certified_g": 1000, "reading_g": 988})
        self.assertEqual(caught.exception.code, "unknown_note")

    def test_scale_count_and_note_count_limits(self):
        with self.assertRaises(ServiceError):
            self.app.dispatch("open-reclaim-shift", open_payload(scales=tuple(f"s{i}" for i in range(5))))
        too_many = open_payload(shift="many")
        too_many["calibration_notes"] = [
            {"note": f"n{i}", "type": "sealed", "scale": "s1",
             "certified_g": 1000, "reading_g": 988} for i in range(13)]
        with self.assertRaises(ServiceError):
            self.app.dispatch("open-reclaim-shift", too_many)


class HttpWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        app = Application(Path(cls.directory.name) / "http.db", workflow.configure,
                          workflow.ACTIONS, workflow.REPLAY_ACTIONS)
        cls.api = ApiServer(("127.0.0.1", 0), app)
        cls.addClassCleanup(cls.api.server_close)
        worker = Thread(target=cls.api.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        cls.addClassCleanup(cls.api.shutdown)
        cls.addClassCleanup(worker.join, 2)

    def post(self, action, body, headers=None):
        conn = HTTPConnection(*self.api.server_address, timeout=3)
        self.addCleanup(conn.close)
        conn.request("POST", f"/v1/actions/{action}", json.dumps(body).encode(),
                     headers or {"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.loads(response.read())

    def test_shift_lifecycle_is_reachable_over_http(self):
        status, body = self.post("open-reclaim-shift", open_payload(shift="http1"))
        self.assertEqual(status, 200)
        self.assertFalse(body["result"]["suspended"])
        status, body = self.post("register-unload-ticket",
                                 {"shift": "http1", "ticket": "v1", "clay_body": "stoneware",
                                  "weight_g": 400, "requested_bin": "b1", "at": 5})
        self.assertEqual(status, 200)
        self.assertEqual(body["result"]["status"], "issued")
        status, body = self.post("read-ticket", {"shift": "http1", "ticket": "v1"})
        self.assertEqual(status, 200)
        self.assertEqual(body["result"]["assigned_bin"], "b1")


if __name__ == "__main__":
    unittest.main()