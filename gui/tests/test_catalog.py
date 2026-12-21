import json
import tempfile
import unittest
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QUrl
from PySide6.QtQml import QQmlApplicationEngine

from enaible2_gui.backend.catalog_data import DEFAULT_DATA_DIR, load_catalog
from enaible2_gui.backend.models import BagPart, Part
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.backend.text import (
    clean_article_number,
    clean_text,
    part_number_key,
    valid_article_number,
    valid_part_number,
)
from enaible2_gui.controllers.catalog_controller import CatalogController


def _copy_catalog(path: Path, change) -> None:
    for name in ("parts_master.json", "packages_bom.json"):
        document = json.loads((DEFAULT_DATA_DIR / name).read_text(encoding="utf-8"))
        change(name, document)
        (path / name).write_text(json.dumps(document), encoding="utf-8")


class TextRulesTests(unittest.TestCase):
    def test_clean_text_collapses_every_whitespace(self):
        self.assertEqual(clean_text("  M3 \t washer\n"), "M3 washer")
        self.assertEqual(clean_text("\xa0ABC\u2009 1001 "), "ABC 1001")

    def test_part_number_key_ignores_case_and_spacing(self):
        self.assertEqual(part_number_key("abc  1001"), part_number_key("ABC 1001"))
        self.assertNotEqual(part_number_key("ABC 1001"), part_number_key("ABC1001"))

    def test_part_number_length(self):
        self.assertTrue(valid_part_number("x" * 24))
        self.assertFalse(valid_part_number("x" * 25))
        self.assertFalse(valid_part_number(""))

    def test_article_number_format(self):
        self.assertEqual(clean_article_number(" 10 01 "), "1001")
        for good in ("1", "1001", "123456", "99999999"):
            self.assertTrue(valid_article_number(good), good)
        for bad in ("", "0123", "123456789", "12a", "P73"):
            self.assertFalse(valid_article_number(bad), bad)


class CatalogTests(unittest.TestCase):
    def test_example_catalog_and_bom(self):
        parts, bags = load_catalog(DEFAULT_DATA_DIR)
        self.assertEqual(len(parts), 6)
        self.assertEqual(len(bags), 2)
        first = next(b for b in bags if b.id == "1001")
        self.assertEqual(first.p_number, 1)
        self.assertEqual(first.description, "Screw kit M3 short")
        self.assertEqual([(p.class_number, p.qty) for p in first.parts], [(0, 4), (3, 4), (5, 4)])
        by_class = {p.class_number: p for p in parts}
        self.assertEqual(by_class[0].part_number, "100-001")
        self.assertEqual((by_class[5].part_number, by_class[5].description), ("100-020", "M3 hex nut"))
        self.assertFalse(any(p.trained for p in parts))

    def test_whitespace_is_collapsed_and_component_part_number_is_optional(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)

            def change(name, document):
                if name == "parts_master.json":
                    document["parts"][0]["description"] = "  M3x6   cylinder\thead screw "
                else:
                    del document["packages"][0]["components"][0]["part_number"]

            _copy_catalog(path, change)
            parts, bags = load_catalog(path)
            self.assertEqual(parts[0].description, "M3x6 cylinder head screw")
            self.assertEqual(bags[0].parts[0].class_number, 0)

    def test_bom_part_number_must_match_part_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)

            def wrong_part_number(name, document):
                if name == "packages_bom.json":
                    document["packages"][0]["components"][0]["part_number"] = "999-999"

            _copy_catalog(path, wrong_part_number)
            with self.assertRaisesRegex(ValueError, "wrong part number"):
                SqliteRepository(path / "catalog.db", catalog_dir=path)

    def test_duplicate_part_number_in_master_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)

            def duplicate(name, document):
                if name == "parts_master.json":
                    document["parts"][1]["part_number"] = "100-001 "

            _copy_catalog(path, duplicate)
            with self.assertRaisesRegex(ValueError, "Duplicate part numbers"):
                SqliteRepository(path / "catalog.db", catalog_dir=path)

    def test_master_data_is_read_only_at_the_very_first_start(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            db = path / "catalog.db"
            repo = SqliteRepository(db)
            self.assertEqual(repo._meta("catalog_source"), "master_data")
            part = repo.get_part(0)
            repo.upsert_part(
                part.model_copy(
                    update={"description": "edited", "images": 23, "instances": 4, "trained": True}
                )
            )
            repo.create_part(
                Part(class_number=90, part_number="999-999", description="Local", locally_edited=True)
            )
            repo.close()

            def collide(name, document):
                # Conflicts with the local catalog: part number of local class 90, unknown class.
                if name == "parts_master.json":
                    document["parts"][0]["part_number"] = "999-999"
                else:
                    document["packages"][0]["components"][0]["class_number"] = 999

            _copy_catalog(path, collide)
            repo = SqliteRepository(db, catalog_dir=path)
            try:
                part = repo.get_part(0)
                self.assertEqual((part.description, part.images, part.trained), ("edited", 23, True))
                self.assertEqual(repo.get_part(90).part_number, "999-999")
                self.assertEqual(repo.reserve_class_number(), 91)
                self.assertEqual(len(repo.list_bags()), 2)
            finally:
                repo.close()

    def test_deleted_parts_and_bags_stay_deleted_after_restarts(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "catalog.db"
            repo = SqliteRepository(db)
            repo.delete_part(0)
            repo.delete_bag("1001")
            repo.close()
            for _ in range(2):
                repo = SqliteRepository(db)
                try:
                    self.assertIsNone(repo.get_part(0))
                    self.assertIsNone(repo.get_bag("1001"))
                    self.assertEqual(len(repo.list_parts()), 5)
                finally:
                    repo.close()

    def test_everything_deleted_is_not_a_first_start(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "catalog.db"
            repo = SqliteRepository(db)
            for part in repo.list_parts():
                repo.delete_part(part.class_number)
            for bag in repo.list_bags():
                repo.delete_bag(bag.id)
            repo.close()
            repo = SqliteRepository(db)
            try:
                self.assertEqual((repo.list_parts(), repo.list_bags()), ([], []))
            finally:
                repo.close()

    def test_database_without_origin_mark_is_kept_as_it_is(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            db = path / "catalog.db"
            repo = SqliteRepository(db)
            repo.delete_bag("1001")
            with repo._conn:
                repo._conn.execute("DELETE FROM metadata WHERE key = 'catalog_source'")
            repo.close()
            (path / "parts_master.json").write_text("broken", encoding="utf-8")
            repo = SqliteRepository(db, catalog_dir=path)
            try:
                self.assertEqual(repo._meta("catalog_source"), "existing")
                self.assertIsNone(repo.get_bag("1001"))
            finally:
                repo.close()

    def test_corrupt_database_is_moved_aside_and_rebuilt_with_a_notice(self):
        from enaible2_gui.backend.services import open_catalog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            db = path / "catalog.db"
            repo = SqliteRepository(db)
            for _ in range(10):
                repo.reserve_class_number()  # counter 16
            repo.delete_bag("1001")
            repo.close()
            data = bytearray(db.read_bytes())
            data[4096:8192] = b"\xff" * 4096  # a destroyed page (power loss, bad flash)
            db.write_bytes(bytes(data))
            repo = open_catalog(db)
            try:
                aside = path / "catalog.db.corrupt-1"
                self.assertTrue(aside.is_file(), "never deleted")
                self.assertEqual(aside.read_bytes(), bytes(data))
                self.assertIn("corrupt", repo.notice())
                self.assertIn(str(aside), repo.notice())
                self.assertIsNotNone(repo.get_bag("1001"), "rebuilt from the initial files")
                self.assertGreaterEqual(repo.reserve_class_number(), 16)
            finally:
                repo.close()
            repo = open_catalog(db)  # the notice stays until someone confirms it
            try:
                self.assertIn("corrupt", repo.notice())
                repo.clear_notice()
                self.assertEqual(repo.notice(), "")
            finally:
                repo.close()

    def test_a_file_that_is_no_database_keeps_its_class_counter_if_readable(self):
        from enaible2_gui.backend.services import open_catalog

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            db = path / "catalog.db"
            db.write_bytes(b"not a database at all" * 100)
            (path / "catalog.db.corrupt-1").write_bytes(b"earlier")
            repo = open_catalog(db)
            try:
                self.assertEqual((path / "catalog.db.corrupt-1").read_bytes(), b"earlier")
                self.assertTrue((path / "catalog.db.corrupt-2").is_file())
                self.assertEqual(len(repo.list_parts()), 6)
            finally:
                repo.close()

    def test_class_sequence_never_reuses_deleted_number(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "catalog.db"
            repo = SqliteRepository(db)
            try:
                first = repo.reserve_class_number()
                self.assertEqual(first, 6)
                repo.create_part(Part(class_number=first, part_number="A", description="A"))
                repo.delete_part(first)
                repo._conn.close()
                repo = SqliteRepository(db)
                self.assertEqual(repo.reserve_class_number(), 7)
            finally:
                repo._conn.close()

    def test_repository_refuses_taken_class_or_part_number(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = SqliteRepository(Path(directory) / "catalog.db")
            try:
                with self.assertRaisesRegex(ValueError, "Class number 0"):
                    repo.create_part(Part(class_number=0, part_number="NEW", description="x"))
                with self.assertRaisesRegex(ValueError, "already in the catalog"):
                    repo.create_part(Part(class_number=200, part_number="100-001 ", description="x"))
            finally:
                repo._conn.close()


class CatalogControllerTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.repo = SqliteRepository(Path(self._dir.name) / "catalog.db")
        self.controller = CatalogController(self.repo)

    def tearDown(self):
        self.repo._conn.close()
        self._dir.cleanup()

    def test_create_bag_needs_free_article_number_and_p_number(self):
        c = self.controller
        self.assertEqual(c.createBag("1001", 999, "Duplicate article number", {"0": 1}), "")
        self.assertEqual(c.createBag("12345678", 1, "Duplicate P number", {"0": 1}), "")
        self.assertEqual(c.createBag("0123", 999, "Leading zero", {"0": 1}), "")
        self.assertEqual(c.createBag("123456789", 999, "Too long", {"0": 1}), "")
        self.assertEqual(c.createBag("12345678", 999, "Unknown part", {"5000": 1}), "")
        self.assertEqual(c.createBag("12345678", 999, "No parts", {}), "")

        bag_id = c.createBag(" 1234 5678 ", 999, "  Local \n bag ", {"0": 2, "3": 1})
        self.assertEqual(bag_id, "12345678")
        bag = self.repo.get_bag(bag_id)
        self.assertEqual((bag.p_number, bag.description), (999, "Local bag"))
        self.assertEqual(bag.parts, [BagPart(class_number=0, qty=2), BagPart(class_number=3, qty=1)])
        self.assertFalse(c.isArticleNumberAvailable("12345678"))
        self.assertFalse(c.isPNumberAvailable(999))
        # the description is optional
        self.assertEqual(c.createBag("12345679", 998, " \t ", {"0": 1}), "12345679")
        self.assertEqual(self.repo.get_bag("12345679").description, "")

    def test_update_bag_keeps_keys(self):
        c = self.controller
        self.assertTrue(c.updateBag("1001", "Changed", {"0": 3}))
        bag = self.repo.get_bag("1001")
        self.assertEqual((bag.id, bag.p_number, bag.description), ("1001", 1, "Changed"))
        self.assertTrue(c.updateBag("1001", "", {"0": 3}))  # description optional
        self.assertEqual(self.repo.get_bag("1001").description, "")
        self.assertFalse(c.updateBag("1001", "x", {"0": 0}))

    def test_article_number_checks(self):
        c = self.controller
        self.assertTrue(c.isArticleNumberAvailable(" 12345 "))
        self.assertFalse(c.isArticleNumberAvailable("1001"))
        self.assertFalse(c.isArticleNumberAvailable(""))
        self.assertTrue(c.isArticleNumberValid("1001"))
        self.assertFalse(c.isArticleNumberValid("0123"))

    def test_part_number_checks_ignore_case_and_spacing(self):
        c = self.controller
        self.assertFalse(c.isPartNumberAvailable(" 100-001 "))
        self.assertTrue(c.isPartNumberAvailable("100-001", 0), "a part may keep its own part number")
        self.assertTrue(c.isPartNumberAvailable("ABC M10"))
        self.assertFalse(c.isPartNumberAvailable("x" * 25))
        self.assertFalse(c.isPartNumberAvailable("   "))

    def test_update_part_keeps_class_and_training(self):
        c = self.controller
        part = self.repo.get_part(0)
        immutable = (part.class_number, part.images, part.trained)
        self.assertFalse(c.updatePart(0, "100-002", "Taken part number"))
        self.assertTrue(c.updatePart(0, "100-001", "  "))
        self.assertEqual(self.repo.get_part(0).description, "")
        self.assertTrue(c.updatePart(0, " 100-001 ", " New \t text "))
        updated = self.repo.get_part(0)
        self.assertEqual((updated.class_number, updated.images, updated.trained), immutable)
        self.assertEqual((updated.part_number, updated.description), ("100-001", "New text"))
        self.assertTrue(updated.locally_edited)

    def test_serialized_part_has_no_name_and_class_as_id(self):
        part = self.controller.getPart(0)
        self.assertEqual(part["id"], 0)
        self.assertEqual(part["part_number"], "100-001")
        self.assertNotIn("name", part)
        self.assertNotIn("classNumber", part)
        bag = self.controller.getBag("1001")
        self.assertNotIn("name", bag)
        self.assertEqual(bag["parts"][0], {"id": 0, "qty": 4})


@pytest.mark.parametrize(
    ("save", "bag_id", "expected"),
    [
        ('catalog.createBag("12345678", 999, "From QML", selected)', "12345678", "12345678"),
        ('catalog.updateBag("1001", "From QML", selected)', "1001", True),
    ],
)
def test_bag_save_from_qml(qapp, tmp_path, save, bag_id, expected):
    repo = SqliteRepository(tmp_path / "catalog.db")
    controller = CatalogController(repo)
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("catalog", controller)
    warnings = []
    engine.warnings.connect(lambda errors: warnings.extend(error.toString() for error in errors))
    try:
        engine.loadData(
            (
                "import QtQml\nQtObject {\n"
                '    property var selected: ({"0": 2, "3": 1})\n'
                "    property var result\n"
                f"    Component.onCompleted: result = {save}\n"
                "}\n"
            ).encode(),
            QUrl(),
        )
        assert engine.rootObjects(), warnings
        obj = engine.rootObjects()[0]
        assert obj.property("result") == expected
        bag = repo.get_bag(bag_id)
        assert bag.description == "From QML"
        assert bag.parts == [BagPart(class_number=0, qty=2), BagPart(class_number=3, qty=1)]
        assert warnings == []
    finally:
        # Destroy QML bindings before the controller and its repository.
        shiboken6.delete(engine)
        repo._conn.close()


if __name__ == "__main__":
    unittest.main()
