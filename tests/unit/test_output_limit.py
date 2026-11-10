import unittest

from qwen_asr.engines.base import GenerationChunk
from qwen_asr.inferencers.base import PreparedASRInput
from qwen_asr.inferencers.errors import ASROutputLimitExceeded
from qwen_asr.inferencers.text.output_limit import ChineseOutputLimiter
from tests.fakes import TextTokenizer


def chunk(text, ids=None):
    return GenerationChunk(text, tuple(map(ord, text)) if ids is None else tuple(ids))


class ChineseOutputLimitTest(unittest.TestCase):
    def limiter(self, *, language=None, samples=16000, sample_rate=16000, rate=2):
        return ChineseOutputLimiter(TextTokenizer(),
            PreparedASRInput({}, samples, sample_rate, language), rate)

    def test_actual_token_ids_not_character_count(self):
        limiter = self.limiter(rate=1)
        limiter.push(chunk('language Chinese<asr_text>', [*map(ord, 'language Chinese'), 2000001]))
        self.assertEqual(limiter.push(chunk('你好', [2000000])), '你好')
        self.assertEqual(limiter.observed, 1)
        limiter.push(chunk('', [0]))
        self.assertEqual(limiter.finish(), '')

    def test_header_and_body_in_same_token_and_split_header(self):
        limiter = self.limiter(rate=1)
        for part in ('lang', 'uage ', 'Chi', 'nese'):
            self.assertEqual(limiter.push(chunk(part)), '')
        self.assertEqual(limiter.push(chunk('<asr_text>你好', [2000002])),
                         'language Chinese<asr_text>你好')
        self.assertEqual(limiter.observed, 1)

    def test_segmentation_does_not_change_budget(self):
        text = 'language Chinese<asr_text>你，好Hello 12'
        for size in (1, 3, len(text)):
            limiter = self.limiter(rate=3)
            with self.subTest(size=size), self.assertRaises(ASROutputLimitExceeded) as error:
                for offset in range(0, len(text), size):
                    limiter.push(chunk(text[offset:offset+size]))
            self.assertEqual(error.exception.observed, 4)

    def test_forced_chinese_plain_body_and_echo(self):
        for prefix in ('', 'language Chinese<asr_text>'):
            limiter = self.limiter(language='Chinese', rate=1)
            limiter.push(chunk(prefix))
            self.assertEqual(limiter.push(chunk('你')), '你')
            with self.assertRaises(ASROutputLimitExceeded):
                limiter.push(chunk('好'))

    def test_exact_budget_and_end_controls_are_successful(self):
        limiter = self.limiter(language='Chinese')
        self.assertEqual(limiter.push(chunk('你好')), '你好')
        self.assertEqual(limiter.observed, 2)
        self.assertEqual(limiter.push(chunk('', [0, 1])), '')
        self.assertEqual(limiter.observed, 2)
        self.assertEqual(limiter.finish(), '')

    def test_zero_budget_and_integer_duration_rounding(self):
        limiter = self.limiter(samples=82079, rate=10)
        self.assertEqual(limiter.budget, 51)
        limiter = self.limiter(language='Chinese', samples=1, rate=10)
        self.assertEqual(limiter.budget, 0)
        with self.assertRaises(ASROutputLimitExceeded) as error:
            limiter.push(chunk('你'))
        self.assertIn('CHINESE_OUTPUT_TOKEN_LIMIT_EXCEEDED', str(error.exception))

    def test_empty_text_tokens_still_count(self):
        limiter = self.limiter(language='Chinese', rate=1)
        limiter.push(chunk('你'))
        with self.assertRaises(ASROutputLimitExceeded):
            limiter.push(chunk('', [2000000]))

    def test_other_languages_and_unknown_are_not_limited(self):
        for header in ('English', 'Japanese', 'None', 'Unrecognised'):
            limiter = self.limiter(rate=1)
            text = f'language {header}<asr_text>hello world, 你好'
            self.assertEqual(limiter.push(chunk(text)), text)
            self.assertEqual(limiter.observed, 0)
        limiter = self.limiter(rate=1)
        self.assertEqual(limiter.push(chunk('plain output without a language label')), '')
        self.assertEqual(limiter.finish(), 'plain output without a language label')

    def test_disabled_and_forced_non_chinese_do_not_read_tokenizer(self):
        for language, rate in ((None, 0), ('Chinese', 0), ('English', 1), ('Japanese', 1)):
            limiter = ChineseOutputLimiter(None, PreparedASRInput({}, 1, 16000, language), rate)
            text = 'language Chinese<asr_text>你好' * 30
            self.assertEqual(limiter.push(chunk(text)), text)

    def test_repeated_raw_tokens_are_not_discounted(self):
        limiter = self.limiter(language='Chinese', rate=5)
        with self.assertRaises(ASROutputLimitExceeded) as error:
            limiter.push(chunk('哈' * 50))
        self.assertEqual(error.exception.observed, 6)

    def test_unfinished_forced_prefix_is_checked_when_stream_ends(self):
        limiter = self.limiter(language='Chinese', samples=1)
        self.assertEqual(limiter.push(chunk('l')), '')
        with self.assertRaises(ASROutputLimitExceeded):
            limiter.finish()
