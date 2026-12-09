"""Portable handoff safety checks: corrupt archives and wrong destinations fail closed."""
import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile
from scripts.restore_lightgbm_handoff import safe_name, validate_archive, verify_prepared, require_empty

class HandoffSafetyTests(unittest.TestCase):
    def test_archive_paths_reject_parent_absolute_and_windows_separators(self):
        for name in ('../x','/x','a/../x','a\\x','./x',''):
            with self.subTest(name=name),self.assertRaises(ValueError):safe_name(name)
        self.assertEqual(str(safe_name('checkpoints/abc/unit.json')),'checkpoints/abc/unit.json')
    def test_wrong_archive_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('a',b'ok')
            info={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            self.assertEqual(validate_archive(p,info),['a'])
            p.write_bytes(p.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'SHA-256'):validate_archive(p,info)
    def test_duplicate_zip_member_is_rejected(self):
        import warnings
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.zip'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with zipfile.ZipFile(p,'w') as z:z.writestr('a',b'1');z.writestr('a',b'2')
            info={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            with self.assertRaisesRegex(ValueError,'Duplicate'):validate_archive(p,info)
    def test_prepared_bytes_must_match_even_when_size_matches(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'panel.npz';p.write_bytes(b'abc')
            expected={'panel.npz':{'bytes':3,'sha256':hashlib.sha256(b'abc').hexdigest()}}
            verify_prepared(root,expected);p.write_bytes(b'abd')
            with self.assertRaisesRegex(ValueError,'differs'):verify_prepared(root,expected)
    def test_nonempty_and_symlink_destinations_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);require_empty(root)
            (root/'old').write_text('keep')
            with self.assertRaises(ValueError):require_empty(root)
            self.assertEqual((root/'old').read_text(),'keep')
            link=root/'link';link.symlink_to(root,target_is_directory=True)
            with self.assertRaises(ValueError):require_empty(link)

if __name__=='__main__':unittest.main()
