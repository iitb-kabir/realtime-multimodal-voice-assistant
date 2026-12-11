from itertools import product
import unittest

from visual_memory import VisualMemory, compare_labels


class SceneComparisonTest(unittest.TestCase):
    question = "What am I holding?"

    def test_phone_aliases_do_not_report_or_record_a_change(self):
        labels = ("Phone.", "Cell phone.", "Smartphone.")
        for previous, current in product(labels, repeat=2):
            with self.subTest(previous=previous, current=current):
                memory = VisualMemory()
                memory.observe(self.question, "Bottle.")
                memory.observe(self.question, previous)
                self.assertEqual(compare_labels(memory.current.label, current),
                                 f"I still see the same thing: {current}")
                memory.observe(self.question, current)
                self.assertEqual(memory.previous.label, "Bottle")
                self.assertEqual(memory.current.label, current.rstrip("."))

    def test_bottle_to_phone_reports_and_records_a_change(self):
        memory = VisualMemory()
        memory.observe(self.question, "Bottle.")
        self.assertEqual(compare_labels(memory.current.label, "Phone."),
                         "Before: Bottle. Now: Phone.")
        memory.observe(self.question, "Phone.")
        self.assertEqual(memory.previous.label, "Bottle")
        self.assertEqual(memory.current.label, "Phone")

    def test_comparison_reuses_the_direct_identification_question(self):
        memory = VisualMemory()
        for question in ("What am I holding?", "Which object is this?", "Identify the object I'm holding."):
            with self.subTest(question=question):
                memory.observe(question, "Bottle.")
                self.assertEqual(memory.current.prompt, question)

    def test_yes_no_identification_uses_an_open_comparison_question(self):
        memory = VisualMemory()
        memory.observe("Is there a bottle in my hand?", "Yes.")
        self.assertEqual(memory.current.label, "bottle")
        self.assertEqual(memory.current.prompt, "What am I holding?")

    def test_holding_position_question_preserves_the_identified_object(self):
        memory = VisualMemory()
        memory.observe(self.question, "Phone.")
        memory.observe("How am I holding?", "Right hand.")
        self.assertEqual(memory.current.label, "Phone")

    def test_phone_matching_ignores_case_whitespace_and_an_article(self):
        self.assertEqual(compare_labels("Cell  phone.", "A SMARTPHONE!"),
                         "I still see the same thing: A SMARTPHONE!")
        self.assertEqual(compare_labels("Phone case.", "Phone."),
                         "Before: Phone case. Now: Phone.")
