from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import wx

from mainApp_network_analyses import App


def setUpModule():
    global wx_app
    wx_app = wx.GetApp() or wx.App(False)


class TokenizationTestCase(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.addCleanup(self.app.Destroy)

    def assert_sentence_tokens(self, sentences, expected):
        self.assertEqual(
            [[item["token"] for item in sentence] for sentence in sentences],
            expected,
        )


def conllu_row(token_id, form, upos):
    return "\t".join((str(token_id), form, "_", upos, "_", "_", "_", "_", "_", "_"))


class ConlluTokenizationTests(TokenizationTestCase):
    def parse_fixture(self, text, conllu):
        pipeline = Mock()
        pipeline.process.return_value = conllu
        with patch.object(self.app, "getUdpipePipeline", return_value=pipeline):
            sentences = self.app.parseTextWithUdpipe(text)
        pipeline.process.assert_called_once_with(text)
        return sentences

    def test_extracts_words_and_punctuation_in_order(self):
        conllu = "\n".join((
            "# text = Ahoj, Žofia!",
            conllu_row(1, "Ahoj", "INTJ"),
            conllu_row(2, ",", "PUNCT"),
            conllu_row(3, "Žofia", "PROPN"),
            conllu_row(4, "!", "PUNCT"),
            "",
            "",
        ))
        sentences = self.parse_fixture("Ahoj, Žofia!", conllu)
        self.assert_sentence_tokens(sentences, [["Ahoj", ",", "Žofia", "!"]])

    def test_keeps_final_sentence_without_trailing_blank_line(self):
        conllu = "\n".join((
            "# sent_id = 1",
            conllu_row(1, "Prší", "VERB"),
            conllu_row(2, ".", "PUNCT"),
            "",
            "# sent_id = 2",
            conllu_row(1, "Sneží", "VERB"),
        ))
        sentences = self.parse_fixture("Prší. Sneží", conllu)
        self.assert_sentence_tokens(sentences, [["Prší", "."], ["Sneží"]])

    def test_skips_multiword_headers_and_empty_nodes(self):
        conllu = "\n".join((
            conllu_row(1, "Er", "PRON"),
            conllu_row(2, "geht", "VERB"),
            conllu_row("3-4", "zum", "_"),
            conllu_row(3, "zu", "ADP"),
            conllu_row(4, "dem", "DET"),
            conllu_row("4.1", "EMPTY", "VERB"),
            conllu_row(5, "Bahnhof", "NOUN"),
            conllu_row(6, ".", "PUNCT"),
        ))
        sentences = self.parse_fixture("Er geht zum Bahnhof.", conllu)
        self.assert_sentence_tokens(
            sentences, [["Er", "geht", "zu", "dem", "Bahnhof", "."]]
        )

    def test_empty_output_has_no_sentences(self):
        self.assert_sentence_tokens(self.parse_fixture("", ""), [])

    def test_normalizes_curly_quotes_and_ellipsis(self):
        conllu = "\n".join((
            conllu_row(1, "„", "PUNCT"),
            conllu_row(2, "Počkaj", "VERB"),
            conllu_row(3, "…", "PUNCT"),
            conllu_row(4, "“", "PUNCT"),
        ))
        sentences = self.parse_fixture("„Počkaj…“", conllu)
        self.assert_sentence_tokens(sentences, [['"', "Počkaj", "...", '"']])
        self.assertEqual(
            [item["isPunctuation"] for item in sentences[0]],
            [True, False, True, True],
        )

    def test_preserves_periods_inside_abbreviations_and_numbers(self):
        conllu = "\n".join((
            conllu_row(1, "Dr.", "PROPN"),
            conllu_row(2, "Lee", "PROPN"),
            conllu_row(3, "paid", "VERB"),
            conllu_row(4, "14.50", "NUM"),
            conllu_row(5, ".", "PUNCT"),
        ))
        sentences = self.parse_fixture("Dr. Lee paid 14.50.", conllu)
        self.assert_sentence_tokens(sentences, [["Dr.", "Lee", "paid", "14.50", "."]])
        self.assertEqual(
            [item["isPunctuation"] for item in sentences[0]],
            [False, False, False, False, True],
        )

    def test_handles_crlf_and_repeated_sentence_separators(self):
        conllu = "\r\n".join((
            "# sent_id = 1",
            conllu_row(1, "Prší", "VERB"),
            conllu_row(2, ".", "PUNCT"),
            "",
            "",
            "# newpar",
            "# sent_id = 2",
            conllu_row(1, "Sneží", "VERB"),
            conllu_row(2, ".", "PUNCT"),
            "",
            "",
        ))
        sentences = self.parse_fixture("Prší.\r\n\r\nSneží.", conllu)
        self.assert_sentence_tokens(sentences, [["Prší", "."], ["Sneží", "."]])

    def test_skips_malformed_row_without_losing_surrounding_tokens(self):
        conllu = "\n".join((
            conllu_row(1, "Dnes", "ADV"),
            "2\tIncomplete\t_",
            conllu_row(3, "prší", "VERB"),
            conllu_row(4, ".", "PUNCT"),
        ))
        sentences = self.parse_fixture("Dnes prší.", conllu)
        self.assert_sentence_tokens(sentences, [["Dnes", "prší", "."]])

    def test_metadata_only_blocks_do_not_create_empty_sentences(self):
        conllu = "\n".join((
            "# newdoc id = sample",
            "",
            "# newpar id = paragraph",
            "",
            "# sent_id = 1",
            conllu_row(1, "Ahoj", "INTJ"),
            "",
            "# note = end of document",
        ))
        self.assert_sentence_tokens(self.parse_fixture("Ahoj", conllu), [["Ahoj"]])

    def test_keeps_a_punctuation_only_sentence_as_a_separate_block(self):
        conllu = "\n".join((
            conllu_row(1, "?", "PUNCT"),
            "",
            conllu_row(1, "Áno", "INTJ"),
            conllu_row(2, ".", "PUNCT"),
        ))
        sentences = self.parse_fixture("? Áno.", conllu)
        self.assert_sentence_tokens(sentences, [["?"], ["Áno", "."]])

    def test_uses_sentence_separators_even_without_terminal_punctuation(self):
        conllu = "\n".join((
            conllu_row(1, "Prvá", "ADJ"),
            conllu_row(2, "časť", "NOUN"),
            "",
            conllu_row(1, "Druhá", "ADJ"),
            conllu_row(2, "časť", "NOUN"),
        ))
        sentences = self.parse_fixture("Prvá časť\n\nDruhá časť", conllu)
        self.assert_sentence_tokens(sentences, [["Prvá", "časť"], ["Druhá", "časť"]])

    def test_preserves_surface_form_when_the_lemma_differs(self):
        conllu = "1\tMačky\tmačka\tNOUN\t_\t_\t_\t_\t_\t_"
        sentences = self.parse_fixture("Mačky", conllu)
        self.assert_sentence_tokens(sentences, [["Mačky"]])
        self.assertEqual(sentences[0][0]["lemma"], "mačka")


class UdpipeTokenizationTests(TokenizationTestCase):
    def check_language(self, language, text, expected):
        self.app.selectedLanguage = language
        model_path = self.app.modelPaths[language]
        if not model_path.is_file():
            self.skipTest(f"Missing UDPipe model: {model_path.name}")
        self.assert_sentence_tokens(self.app.parseTextWithUdpipe(text), expected)

    def test_slovak(self):
        self.check_language(
            "Slovak",
            "Ahoj, Žofia! Dnes svieti slnko.",
            [["Ahoj", ",", "Žofia", "!"], ["Dnes", "svieti", "slnko", "."]],
        )

    def test_english(self):
        self.check_language(
            "English",
            "Hello, Anna! The sun is shining.",
            [["Hello", ",", "Anna", "!"], ["The", "sun", "is", "shining", "."]],
        )

    def test_german(self):
        self.check_language(
            "German",
            "Hallo, Anna! Die Sonne scheint.",
            [["Hallo", ",", "Anna", "!"], ["Die", "Sonne", "scheint", "."]],
        )

    def test_english_mixed_sentence_endings(self):
        self.check_language(
            "English",
            "Are you ready? Yes, I am! We can go.",
            [
                ["Are", "you", "ready", "?"],
                ["Yes", ",", "I", "am", "!"],
                ["We", "can", "go", "."],
            ],
        )

    def test_english_irregular_spacing(self):
        self.check_language(
            "English",
            "  The\tcat   sat.   It\twas quiet.  ",
            [["The", "cat", "sat", "."], ["It", "was", "quiet", "."]],
        )

    def test_slovak_final_sentence_without_punctuation(self):
        self.check_language(
            "Slovak",
            "Prší. Žofia číta knihu",
            [["Prší", "."], ["Žofia", "číta", "knihu"]],
        )

    def test_slovak_whitespace_only_input(self):
        self.check_language("Slovak", " \t\r\n\r\n  ", [])

    def test_german_reads_utf8_text_with_two_paragraphs(self):
        text = "  Jürgen liest. Er lächelt.\r\n\r\nDraußen schneit es.  "
        with TemporaryDirectory() as directory:
            path = Path(directory) / "german.txt"
            path.write_bytes(text.encode("utf-8"))
            self.check_language(
                "German",
                self.app.readTextFile(path),
                [
                    ["Jürgen", "liest", "."],
                    ["Er", "lächelt", "."],
                    ["Draußen", "schneit", "es", "."],
                ],
            )

    def test_english_decimal_does_not_create_a_sentence_boundary(self):
        self.check_language(
            "English",
            "The value is 3.14 today. We agree.",
            [
                ["The", "value", "is", "3.14", "today", "."],
                ["We", "agree", "."],
            ],
        )

    def test_slovak_single_token_without_punctuation(self):
        self.check_language("Slovak", "Áno", [["Áno"]])


if __name__ == "__main__":
    unittest.main()
