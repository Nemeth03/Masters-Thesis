from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from test_tokenization import TokenizationTestCase, conllu_row, setUpModule


class ConlluPunctuationTests(TokenizationTestCase):
    def parse_tokens(self, *tokens):
        lines = [
            conllu_row(index, token, upos)
            for index, (token, upos) in enumerate(tokens, start=1)
        ]
        return self.parse_conllu(*lines)

    def parse_conllu(self, *lines):
        pipeline = Mock()
        pipeline.process.return_value = "\n".join(lines)
        with patch.object(self.app, "getUdpipePipeline", return_value=pipeline):
            return self.app.parseTextWithUdpipe("")

    def test_keeps_only_selected_marks_in_their_original_positions(self):
        sentences = self.parse_tokens(
            ("Ahoj", "INTJ"), (",", "PUNCT"), ("Žofia", "PROPN"),
            ("!", "PUNCT"), ("Prší", "VERB"), (".", "PUNCT"),
        )
        cases = (
            ({}, ["ahoj", "žofia", "prší"]),
            ({"comma": ","}, ["ahoj", ",", "žofia", "prší"]),
            ({"comma": ",", "period": "."}, ["ahoj", ",", "žofia", "prší", "."]),
            (self.app.punctuation, ["ahoj", ",", "žofia", "!", "prší", "."]),
        )
        for selection, expected in cases:
            with self.subTest(selected=tuple(selection)):
                self.assertEqual(self.app.filterUdpipeTokens(sentences, selection), expected)

    def test_quote_and_ellipsis_variants_share_normalized_tokens(self):
        sentences = self.parse_tokens(
            ("„", "PUNCT"), ("Počkaj", "VERB"), ("…", "PUNCT"), ("“", "PUNCT"),
            ('"', "PUNCT"), ("Ešte", "ADV"), ("...", "PUNCT"), ('"', "PUNCT"),
        )
        selection = {"quotation": self.app.punctuation["quotation"], "ellipsis": "..."}
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences, selection),
            ['"', "počkaj", "...", '"', '"', "ešte", "...", '"'],
        )

    def test_parentheses_and_square_brackets_are_separate_categories(self):
        sentences = self.parse_tokens(
            ("(", "PUNCT"), ("Áno", "INTJ"), (")", "PUNCT"),
            ("[", "PUNCT"), ("Nie", "INTJ"), ("]", "PUNCT"),
        )
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences, {"parenthesis": "()"}),
            ["(", "áno", ")", "nie"],
        )
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences, {"brackets": "[]"}),
            ["áno", "[", "nie", "]"],
        )

    def test_hyphen_en_dash_and_em_dash_can_be_selected_independently(self):
        sentences = self.parse_tokens(
            ("-", "PUNCT"), ("–", "PUNCT"), ("—", "PUNCT"),
        )
        for category, mark in (("hyphen", "-"), ("enDash", "–"), ("emDash", "—")):
            with self.subTest(category=category):
                self.assertEqual(self.app.filterUdpipeTokens(sentences, {category: mark}), [mark])

    def test_recognizes_known_punctuation_without_the_punct_tag(self):
        sentences = self.parse_tokens(("Ahoj", "INTJ"), (",", "X"))
        self.assertTrue(sentences[0][1]["isPunctuation"])
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["ahoj"])
        self.assertEqual(self.app.filterUdpipeTokens(sentences, {"comma": ","}), ["ahoj", ","])

    def test_unsupported_mark_is_omitted_even_with_all_categories_selected(self):
        sentences = self.parse_tokens(("Ahoj", "INTJ"), ("¡", "PUNCT"))
        self.assertTrue(sentences[0][1]["isPunctuation"])
        self.assertEqual(self.app.filterUdpipeTokens(sentences, self.app.punctuation), ["ahoj"])

    def test_empty_document_stays_empty_with_all_categories_selected(self):
        sentences = self.parse_conllu()
        self.assertEqual(self.app.filterUdpipeTokens(sentences, self.app.punctuation), [])

    def test_punctuation_only_input_preserves_repeated_selected_marks(self):
        sentences = self.parse_tokens(
            ("!", "PUNCT"), ("?", "PUNCT"), ("!", "PUNCT"),
        )
        self.assertEqual(self.app.filterUdpipeTokens(sentences), [])
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences, {"exclamation": "!"}), ["!", "!"]
        )

    def test_selecting_braces_retains_both_sides_of_a_nested_pair(self):
        sentences = self.parse_tokens(
            ("[", "PUNCT"), ("{", "PUNCT"), ("x", "NOUN"),
            ("}", "PUNCT"), ("]", "PUNCT"),
        )
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences, {"braces": "{}"}), ["{", "x", "}"]
        )

    def test_standalone_apostrophes_normalize_without_selecting_quotes(self):
        sentences = self.parse_tokens(
            ("‘", "PUNCT"), ("Slovo", "NOUN"), ("’", "PUNCT"), ('"', "PUNCT"),
        )
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences, {"apostrophe": "'"}),
            ["'", "slovo", "'"],
        )

    def test_apostrophe_inside_a_word_is_preserved_without_punctuation(self):
        sentences = self.parse_tokens(("O’Neill", "PROPN"), (".", "PUNCT"))
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["o’neill"])

    def test_colon_and_semicolon_can_be_filtered_independently(self):
        sentences = self.parse_tokens(
            ("A", "X"), (":", "PUNCT"), ("B", "X"), (";", "PUNCT"), ("C", "X"),
        )
        cases = (
            ({"colon": ":"}, ["a", ":", "b", "c"]),
            ({"semicolon": ";"}, ["a", "b", ";", "c"]),
        )
        for selection, expected in cases:
            with self.subTest(selected=tuple(selection)):
                self.assertEqual(self.app.filterUdpipeTokens(sentences, selection), expected)

    def test_selecting_full_stop_does_not_include_ellipsis(self):
        sentences = self.parse_tokens(
            ("No", "INTJ"), ("…", "PUNCT"), ("Áno", "INTJ"), (".", "PUNCT"),
        )
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences, {"period": "."}), ["no", "áno", "."]
        )

    def test_punctuation_lemma_supplies_the_selectable_mark(self):
        sentences = self.parse_conllu("1\tCOMMA\t,\tX\t_\t_\t_\t_\t_\t_")
        self.assertTrue(sentences[0][0]["isPunctuation"])
        self.assertEqual(self.app.filterUdpipeTokens(sentences, {"comma": ","}), [","])

    def test_unknown_selection_key_is_ignored(self):
        sentences = self.parse_tokens(("Slovo", "NOUN"), ("?", "PUNCT"))
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences, {"unknown": "?"}), ["slovo"]
        )


class UdpipePunctuationTests(TokenizationTestCase):
    def check_file(self, language, text, cases):
        self.app.selectedLanguage = language
        model_path = self.app.modelPaths[language]
        if not model_path.is_file():
            self.skipTest(f"Missing UDPipe model: {model_path.name}")

        with TemporaryDirectory() as directory:
            self.app.inputTextFile = Path(directory) / "sample.txt"
            self.app.inputTextFile.write_text(text, encoding="utf-8")
            for selection, expected in cases:
                with self.subTest(selected=tuple(selection)):
                    self.assertEqual(self.app.processTextFile(selection), expected)

    def test_english_keeps_only_commas_and_full_stops(self):
        self.check_file(
            "English", "Wait, please. Go!",
            (
                ({}, ["wait", "please", "go"]),
                ({"comma": ",", "period": "."}, ["wait", ",", "please", ".", "go"]),
            ),
        )

    def test_slovak_with_and_without_punctuation(self):
        self.check_file(
            "Slovak", "Mačky videli psa, však?",
            (
                ({}, ["mačka", "vidieť", "pes", "však"]),
                (self.app.punctuation, ["mačka", "vidieť", "pes", ",", "však", "?"]),
            ),
        )

    def test_german_keeps_both_parentheses_without_the_exclamation_mark(self):
        self.check_file(
            "German", "Hallo (Anna)!",
            (
                ({}, ["hallo", "anna"]),
                ({"parenthesis": "()"}, ["hallo", "(", "anna", ")"]),
            ),
        )

    def test_empty_english_file_with_all_categories_selected(self):
        self.check_file("English", "", ((self.app.punctuation, []),))

    def test_german_file_with_only_punctuation(self):
        self.check_file(
            "German", "! ? !",
            (({}, []), ({"question": "?"}, ["?"]), (self.app.punctuation, ["!", "?", "!"])),
        )


if __name__ == "__main__":
    unittest.main()
