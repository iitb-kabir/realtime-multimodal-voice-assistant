import asyncio
import unittest

from server import AnswerContext, AnswerPreview, Recording, View, is_complete_object_question
from visual_memory import Fact


class ObjectQuestionEndpointTest(unittest.TestCase):
    def test_complete_identification_questions_can_end_early(self):
        for question in ("What am I holding?", "What object am I holding?", "What's this?"):
            with self.subTest(question=question):
                self.assertTrue(is_complete_object_question(question, None))

    def test_scene_change_requires_a_saved_object(self):
        anchor = Fact("What am I holding?", "Phone", "object")
        for question in ("What changed?", "What object changed in the camera view?", "Heart changed."):
            with self.subTest(question=question):
                self.assertTrue(is_complete_object_question(question, anchor))
                self.assertFalse(is_complete_object_question(question, None))

    def test_partial_and_other_questions_keep_the_normal_endpoint(self):
        anchor = Fact("What am I holding?", "Phone", "object")
        for question in ("What", "What am I?", "What object", "What color is this?", "Mmm."):
            with self.subTest(question=question):
                self.assertFalse(is_complete_object_question(question, anchor))


class AnswerPreviewTest(unittest.IsolatedAsyncioTestCase):
    async def test_only_reuses_a_matching_question_and_context(self):
        view = View(1, 0.0, b"image")
        phone = Fact("What am I holding?", "Phone", "object")
        context = AnswerContext((view,), (), phone, None)
        question = "What am I holding?"
        future = asyncio.get_running_loop().create_future()
        preview = AnswerPreview(context, task=future)
        self.assertFalse(preview.matches(question, context))
        preview.question = question
        self.assertTrue(preview.matches(question, context))
        self.assertFalse(preview.matches("What color is it?", context))
        self.assertFalse(preview.matches(question, AnswerContext((View(2, 0.0, b"image"),), (), phone, None)))
        self.assertFalse(preview.matches(question, AnswerContext((view,), (("Q", "A"),), phone, None)))
        self.assertFalse(preview.matches(question, AnswerContext((view,), (), None, phone)))

        recording = Recording(preview=preview)
        recording.cancel_preview()
        self.assertIsNone(recording.preview)
        self.assertFalse(preview.matches(question, context))
        future.cancel()

    async def test_both_transcripts_can_request_the_same_scene_comparison(self):
        phone = Fact("What am I holding?", "Phone", "object")
        context = AnswerContext((), (), phone, None)
        future = asyncio.get_running_loop().create_future()
        preview = AnswerPreview(context, question="Heart changed.", task=future)
        self.assertTrue(preview.matches("What object changed in the camera view?", context))
        self.assertFalse(preview.matches("What was in view before?", context))
        future.cancel()

    async def test_failed_preview_leaves_normal_answer_path_available(self):
        context = AnswerContext((), (), None, None)
        future = asyncio.get_running_loop().create_future()
        future.set_exception(RuntimeError("speculative inference failed"))
        question = "What am I holding?"
        preview = AnswerPreview(context, question=question, task=future)
        self.assertFalse(preview.matches(question, context))
