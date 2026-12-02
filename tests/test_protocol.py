"""Scientific safeguards and a small end-to-end test on SYNTHETIC data only."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from sms_robustness.alterations import (alter, augment_training, condition_frame, conditions, normalize_text)
from sms_robustness.common import stable_seed, write_json
from sms_robustness.data import grouped_ids, review_sheet, validate_review
from sms_robustness.diagnostics import cross_split_similarity
from sms_robustness.evaluation import evaluate, freeze
from sms_robustness.metrics import choose_threshold, mean_seed_f1, paired_bootstrap
from sms_robustness.models import CharacterCNN, CharacterEncoder, load_artifact, set_seed
from sms_robustness.training import train_baselines, train_cnns


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        set_seed(17)

    def test_alterations_are_reproducible_and_budgeted(self):
        for family in ("substitution", "punctuation", "spacing"):
            a, meta = alter("Claim your special reward tomorrow 123456", family, .1, 42)
            b, meta2 = alter("Claim your special reward tomorrow 123456", family, .1, 42)
            self.assertEqual((a, meta), (b, meta2))
            self.assertEqual(meta["edits"], int(np.ceil(.1 * meta["eligible"])))
            self.assertIn("123456", a)
        text = "123456 https://example.com account123"
        self.assertEqual(alter(text, "substitution", .1, 4)[0], text)

    def test_spam_pairing_and_heldout_policy(self):
        frame = pd.DataFrame({"id": ["a", "b"], "text": ["special reward claim", "meeting tomorrow evening"], "label": [1, 0]})
        spam_only = ("spam_only__substitution__10", "substitution", .1, "spam_only")
        all_msg = ("all_messages__substitution__10", "substitution", .1, "all_messages")
        a, _ = condition_frame(frame, spam_only, 9)
        b, _ = condition_frame(frame, all_msg, 9)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], frame.text.iloc[1])
        self.assertNotEqual(b[1], a[1])
        self.assertTrue(all(c[1] != "spacing" and c[2] < .2 for c in conditions()))
        self.assertEqual(len(conditions(final=True)), 11)

    def test_augmentation_keeps_originals_and_class_ratio(self):
        frame = pd.DataFrame({"id": ["a", "b", "c"], "label": [0, 0, 1],
                              "text": ["meeting tomorrow", "dinner tonight", "special reward claim"]})
        a = augment_training(frame, 17)
        pd.testing.assert_frame_equal(a.iloc[:3].reset_index(drop=True), frame)
        self.assertEqual(a.label.mean(), frame.label.mean())

    def test_normalization_preserves_numbers(self):
        self.assertEqual(normalize_text("FR33 fr-ee 0123457 0778812345"), "free free 0123457 0778812345")
        self.assertEqual(normalize_text("fr ee"), "fr ee")

    def test_normalization_preserves_prices_ranges_phones_times_and_ordinals(self):
        unchanged = ["£1.50", "10-15", "0800-123-4567", "5pm", "1st", "2nd", "3.50", "12:30"]
        for text in unchanged:
            with self.subTest(text=text):
                self.assertEqual(normalize_text(text), text)
        for original, expected in [("fr33", "free"), ("f.r.e.e", "free"), ("pr-ize", "prize"), ("ca5h", "cash")]:
            self.assertEqual(normalize_text(original), expected)

    def test_sentence_final_words_are_altered_but_urls_and_identifiers_are_not(self):
        text = "Call now. Reply: YES prize... STOP."
        result, meta = alter(text, "substitution", 1., 17)
        self.assertIn("R3ply:", result)
        self.assertIn("pr1z3...", result)
        self.assertIn("570P.", result)
        for protected in ["http://example.com", "https://host.org/path", "www.example.com", "example.com", "mail@example.com", "account123", "123account", "mailto:mail@example.com"]:
            for family in ["substitution", "punctuation", "spacing"]:
                with self.subTest(text=protected, family=family):
                    self.assertEqual(alter(protected, family, 1., 17)[0], protected)

    def test_nearest_training_similarity_is_diagnostic_only(self):
        train = pd.DataFrame({"id": ["a", "b"], "text": ["claim your special reward now", "meeting tomorrow evening for dinner"]})
        held = pd.DataFrame({"id": ["q"], "text": ["claim your special reward now"]})
        rows, summary = cross_split_similarity(train, held)
        self.assertAlmostEqual(rows.max_train_cosine.iloc[0], 1., places=12)
        self.assertEqual(rows.nearest_train_id.iloc[0], "a")
        self.assertEqual(summary["counts_at_or_above"]["0.99"], 1)

    def test_bootstrap_drop_sign_positive_means_more_degradation(self):
        y = np.array([0, 0, 1, 1])
        clean = np.array([[0, 0, 1, 1]])
        altered_a = np.array([[0, 0, 1, 0]])
        r = paired_bootstrap(y, ["a", "b", "c", "d"], altered_a, clean,
                             clean_a=clean, clean_b=clean, repetitions=50)
        self.assertAlmostEqual(r["difference"], 1 / 3)

    def test_near_duplicate_templates_group_together(self):
        texts = ["Call 123456 now to claim your special prize", "Call 987654 now to claim your special prize",
                 "We are meeting tomorrow evening for dinner"]
        groups = grouped_ids(texts)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_encoder_train_only_and_padding_mask(self):
        encoder = CharacterEncoder.fit(["short example", "longer training message"])
        self.assertNotIn("☃", encoder.vocab)
        x, lengths = encoder.encode(["short"])
        unknown, _ = encoder.encode(["☃"])
        self.assertEqual(unknown[0, 0].item(), 1)
        model = CharacterCNN(len(encoder.vocab) + 2, filters=4, dropout=0).eval()
        longer = torch.nn.functional.pad(x, (0, 30))
        with torch.no_grad():
            torch.testing.assert_close(model(x, lengths), model(longer, lengths))
        self.assertEqual(model.embedding.padding_idx, 0)

    def test_shared_threshold_objective_and_bootstrap_pairing(self):
        y = np.array([0, 0, 1, 1])
        probabilities = np.tile([.1, .2, .8, .9], (3, 1))
        threshold, score = choose_threshold(y, probabilities)
        self.assertEqual(threshold, .5)
        self.assertEqual(score, 1.)
        pred = probabilities >= threshold
        r = paired_bootstrap(y, ["a", "b", "c", "d"], pred, pred, repetitions=50)
        self.assertEqual(r["difference"], 0.)
        self.assertEqual(r["ci_low"], 0.)
        self.assertEqual(r["ci_high"], 0.)

    def test_end_to_end_on_synthetic_data(self):
        """Exercise all CLI internals cheaply; NOT evidence of real-world accuracy.

        The test's reviewer fields simulate a completed review to exercise guards;
        they must never be copied into an actual project's review file.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, run = root / "data", root / "run"
            processed = data / "processed"
            processed.mkdir(parents=True)
            for split, n in [("train", 32), ("validation", 12), ("test", 12)]:
                rows = []
                for i in range(n):
                    y = i % 2
                    words = "Claim special reward offer congratulations" if y else "Meeting tomorrow evening dinner family"
                    rows.append({"id": f"{split}{i}", "group": f"{split}g{i // 2}", "text": f"{words} code{i}", "label": y})
                pd.DataFrame(rows).to_csv(processed / f"{split}.csv", index=False)
            cfg = {"name": "main", "search_limit": 12, "training_seeds": [17, 29, 43],
                   "alteration_seed": 2718, "augmentation_seed": 31415, "threads": 2,
                   "embedding_dim": 4, "max_length_cap": 64, "batch_size": 32,
                   "max_epochs": 1, "patience": 1, "bootstrap_repetitions": 20, "bootstrap_seed": 411}
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump(cfg))
            train_baselines(data, run, config)
            train_cnns(data, run, config)
            predict, meta = load_artifact(run / "models" / "cnn_aug_seed17")
            self.assertEqual(predict(["special reward"]).shape, (1,))
            sheet = data / "review.csv"
            review_sheet(data, sheet)
            with self.assertRaises(ValueError):
                freeze(data, run, sheet)
            review = pd.read_csv(sheet).fillna("")
            review["label_preserved"] = "yes"
            review["readable"] = "yes"
            review["reviewer"] = "AUTOMATED SYNTHETIC TEST FIXTURE ONLY"
            review.to_csv(sheet, index=False)
            freeze(data, run, sheet)
            with self.assertRaises(ValueError):
                train_baselines(data, run, config)
            results = evaluate(data, run)
            self.assertEqual(len(results), 12 * 11)
            self.assertTrue((run / "evaluation" / "complete.json").exists())
            self.assertTrue((run / "evaluation" / "cross_split_similarity_summary.json").exists())
            with self.assertRaises(FileExistsError):
                evaluate(data, run)
            for name in ["word_plain", "cnn_aug_seed17"]:
                p1, _ = load_artifact(run / "models" / name)
                p2, _ = load_artifact(run / "models" / name)
                np.testing.assert_allclose(p1(["special reward"]), p2(["special reward"]))


if __name__ == "__main__":
    unittest.main()
