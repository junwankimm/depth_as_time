import json
from pathlib import Path
import tempfile
import unittest

from depth_as_time.toy.experiment_resume import initialize_run, prepare_cell, complete_cell, load_completed_cell


class CompletedCellTests(unittest.TestCase):
    def test_resume_rejects_changed_config_or_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            config = {'args': {'steps': 10}, 'sources': {'a.py': 'abc'}, 'codebook': [[0, 1]]}
            self.assertTrue(initialize_run(out, config, False))
            self.assertFalse(initialize_run(out, config, True))
            with self.assertRaises(FileExistsError):
                initialize_run(out, config, False)
            changed = json.loads(json.dumps(config)); changed['sources']['a.py'] = 'def'
            with self.assertRaisesRegex(ValueError, 'manifest'):
                initialize_run(out, changed, True)

    def test_only_verified_complete_cells_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertIsNone(load_completed_cell(out, 'joint'))
            files = []
            for name in ('joint_flm.pt', 'joint_fmlm.pt', 'joint.json'):
                path = out/name; path.write_text(name); files.append(path)
            complete_cell(out, 'joint', {'answer': 2}, files)
            self.assertEqual(load_completed_cell(out, 'joint'), {'answer': 2})
            files[1].write_text('damaged')
            with self.assertRaisesRegex(ValueError, 'hash'):
                load_completed_cell(out, 'joint')

    def test_interrupted_cell_files_are_preserved_before_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            partial = out/'joint_flm.pt'; partial.write_text('valuable partial weights')
            archived = prepare_cell(out, 'joint')
            self.assertEqual(len(archived), 1)
            self.assertFalse(partial.exists())
            self.assertEqual(Path(archived[0]).read_text(), 'valuable partial weights')
            self.assertIsNone(load_completed_cell(out, 'joint'))

    def test_missing_artifact_in_completed_cell_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            files = [out/name for name in ('joint_flm.pt', 'joint_fmlm.pt', 'joint.json')]
            for path in files:
                path.write_text('data')
            complete_cell(out, 'joint', {}, files)
            files[0].rename(out/'moved.pt')
            with self.assertRaisesRegex(ValueError, 'missing'):
                load_completed_cell(out, 'joint')

    def test_tuple_codebooks_resume_after_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            manifest = {'codebook': [(0, 1), (2, 3)]}
            initialize_run(out, manifest, False)
            self.assertFalse(initialize_run(out, manifest, True))

    def test_cannot_mark_complete_without_both_models_and_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); path = out/'joint_flm.pt'; path.write_text('weights')
            with self.assertRaisesRegex(ValueError, 'both'):
                complete_cell(out, 'joint', {}, [path])


if __name__ == '__main__':
    unittest.main()
