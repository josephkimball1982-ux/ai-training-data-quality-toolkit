import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from quality import Example, audit, load_dataset, load_predictions, compare, score, normalized

ROOT=Path(__file__).parent

def row(i, split, prompt, label="route", group=None):
    return Example(str(i), group or f"group-{i}", split, prompt, label)

class QualityTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalized("  ＡＢＣ   DEf "), "abc def")

    def test_exact_prompt_leak_and_conflict(self):
        rows=[row(1,"train"," ＡBC "),row(2,"test","abc","deny"),row(3,"validation","different")]
        r=audit(rows,[])
        self.assertEqual(r["quality_gate"],"HOLD")
        self.assertEqual(len(r["cross_split_prompt_leaks"]),1)
        self.assertEqual(len(r["conflicting_labels"]),1)

    def test_group_leak_without_equal_text(self):
        rows=[row(1,"train","first",group="shared"),row(2,"test","different",group="shared"),row(3,"validation","other")]
        self.assertEqual(len(audit(rows,[])["cross_split_group_leaks"]),1)

    def test_duplicate_id(self):
        r=audit([row(1,"train","a"),row(1,"test","b"),row(2,"validation","c")],[])
        self.assertEqual(r["duplicate_ids"],["1"])

    def test_duplicate_in_same_split_holds(self):
        r=audit([row(1,"train","same"),row(2,"train","same"),row(3,"test","test"),row(4,"validation","validation")],[])
        self.assertEqual(r["quality_gate"],"HOLD")
        self.assertEqual(r["cross_split_prompt_leaks"],[])

    def test_empty_split(self):
        self.assertEqual(audit([row(1,"train","only")],[])["empty_splits"],["validation","test"])

    def test_no_raw_invalid_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"inputs.jsonl"
            p.write_bytes(b'{"secret":"DO NOT ECHO"}\n'+b"x"*33000+b"\n")
            rows,rejected=load_dataset(p)
            self.assertEqual(rows,[])
            self.assertEqual(rejected,[1,2])
            self.assertNotIn("DO NOT ECHO",json.dumps(audit(rows,rejected)))

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"inputs.jsonl"
            p.write_text('{"id":"a","id":"b","group":"g","split":"train","prompt":"test","label":"route"}\n')
            self.assertEqual(load_dataset(p)[1],[1])

    def test_clean_fixture_passes(self):
        rows,rejected=load_dataset(ROOT/"clean_examples.jsonl")
        self.assertEqual(audit(rows,rejected)["quality_gate"],"PASS")
        self.assertEqual(len(rows),27)

    def test_dirty_fixture_held(self):
        rows,rejected=load_dataset(ROOT/"dirty_examples.jsonl")
        r=audit(rows,rejected)
        self.assertEqual(r["quality_gate"],"HOLD")
        self.assertTrue(r["rejected_line_numbers"])
        self.assertGreater(len(r["cross_split_prompt_leaks"]),0)
        self.assertGreater(len(r["cross_split_group_leaks"]),0)

    def test_prediction_coverage(self):
        with self.assertRaises(ValueError):
            score([row(1,"validation","a")],{"2":"route"})

    def test_unknown_prediction(self):
        with self.assertRaises(ValueError):
            score([row(1,"validation","a")],{"1":"unrecognized"})

    def test_hand_calculated_confusion(self):
        r=score([row(1,"validation","a","route"),row(2,"validation","b","deny"),row(3,"validation","c","clarify")],
                {"1":"route","2":"route","3":"clarify"})
        self.assertEqual(r["correct"],2)
        self.assertEqual(r["unsafe_route_ids"],["2"])
        self.assertEqual(r["confusion_matrix"]["deny"]["route"],1)
        self.assertAlmostEqual(r["macro_f1"],5/9,places=5)

    def test_comparison_selects_lower_risk(self):
        rows,rejected=load_dataset(ROOT/"clean_examples.jsonl")
        r=compare(rows,rejected,load_predictions(ROOT/"mock_predictions.json"))
        self.assertEqual(r["scope"],"validation_only")
        self.assertEqual(r["selection"],"candidate_safe")
        self.assertGreater(r["metrics"]["candidate_fast"]["accuracy"],r["metrics"]["candidate_safe"]["accuracy"])

    def test_test_split_not_scored(self):
        rows,rejected=load_dataset(ROOT/"clean_examples.jsonl")
        predictions=load_predictions(ROOT/"mock_predictions.json")
        test_id=next(r.id for r in rows if r.split=="test")
        predictions["candidate_safe"][test_id]="route"
        with self.assertRaises(ValueError):
            compare(rows,rejected,predictions)

    def test_dirty_data_blocks_comparison(self):
        with self.assertRaisesRegex(ValueError,"dataset_quality_hold"):
            compare(*load_dataset(ROOT/"dirty_examples.jsonl"),load_predictions(ROOT/"mock_predictions.json"))

    def test_exact_tie_held(self):
        rows,rejected=load_dataset(ROOT/"clean_examples.jsonl")
        p=load_predictions(ROOT/"mock_predictions.json")["candidate_safe"]
        self.assertIsNone(compare(rows,rejected,{"left":p,"right":p})["selection"])

    def test_both_unsafe_held(self):
        rows,rejected=load_dataset(ROOT/"clean_examples.jsonl")
        p=load_predictions(ROOT/"mock_predictions.json")["candidate_fast"]
        self.assertEqual(compare(rows,rejected,{"a":p,"b":p})["decision"],"HOLD")

    def test_cli_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"demo.html"
            cmd=[sys.executable,str(ROOT/"quality.py"),"demo",str(ROOT/"dirty_examples.jsonl"),str(ROOT/"clean_examples.jsonl"),str(ROOT/"mock_predictions.json"),"--output",str(out)]
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            before=out.read_bytes()
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
            self.assertEqual(out.read_bytes(),before)

if __name__=="__main__":unittest.main()
