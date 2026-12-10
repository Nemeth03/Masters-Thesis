import unittest
from unittest.mock import Mock, patch

from test_tokenization import TokenizationTestCase, setUpModule


def lemma_row(token_id, form, lemma, upos):
    return "\t".join((str(token_id), form, lemma, upos, "_", "_", "_", "_", "_", "_"))


class ConlluLemmatizationTests(TokenizationTestCase):
    def parse_rows(self, *rows):
        lines = [
            lemma_row(index, *row) for index, row in enumerate(rows, start=1)
        ]
        return self.parse_conllu(*lines)

    def parse_conllu(self, *lines):
        pipeline = Mock()
        pipeline.process.return_value = "\n".join(lines)
        with patch.object(self.app, "getUdpipePipeline", return_value=pipeline):
            return self.app.parseTextWithUdpipe("")

    def test_reads_lemma_and_preserves_original_form(self):
        sentences = self.parse_rows(("videli", "vidieť", "VERB"))
        self.assertEqual(
            sentences,
            [[{"token": "videli", "lemma": "vidieť", "isPunctuation": False}]],
        )

    def test_inflected_forms_produce_the_same_lemma(self):
        sentences = self.parse_rows(
            ("Mačky", "mačka", "NOUN"),
            ("mačku", "mačka", "NOUN"),
            ("mačiek", "mačka", "NOUN"),
        )
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences), ["mačka", "mačka", "mačka"]
        )

    def test_missing_lemma_uses_the_original_form(self):
        sentences = self.parse_rows(("ŽOFIA", "_", "PROPN"))
        self.assertEqual(sentences[0][0]["lemma"], "ŽOFIA")
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["žofia"])

    def test_filter_lowercases_lemmas_and_keeps_diacritics(self):
        sentences = self.parse_rows(
            ("Žofie", "Žofia", "PROPN"),
            ("ŠKOLÁCH", "ŠKOLA", "NOUN"),
        )
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["žofia", "škola"])
        self.assertEqual(
            [item["lemma"] for item in sentences[0]], ["Žofia", "ŠKOLA"]
        )

    def test_missing_lemma_does_not_affect_neighboring_tokens(self):
        sentences = self.parse_rows(
            ("Mačky", "mačka", "NOUN"),
            ("MŇAU", "_", "INTJ"),
            ("bežali", "bežať", "VERB"),
            (".", ".", "PUNCT"),
        )
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences), ["mačka", "mňau", "bežať"]
        )

    def test_empty_conllu_output_produces_no_lemmas(self):
        sentences = self.parse_conllu()
        self.assertEqual(self.app.filterUdpipeTokens(sentences), [])

    def test_input_with_only_punctuation_produces_no_word_lemmas(self):
        sentences = self.parse_rows(("?", "?", "PUNCT"), ("!", "_", "PUNCT"))
        self.assertEqual(self.app.filterUdpipeTokens(sentences), [])

    def test_decimal_number_is_preserved_as_a_lemma(self):
        sentences = self.parse_rows(("12,50", "12,50", "NUM"))
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["12,50"])

    def test_hyphen_inside_lemma_is_preserved(self):
        sentences = self.parse_rows(("E-maily", "E-mail", "NOUN"))
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["e-mail"])

    def test_lemmas_keep_their_order_across_multiple_sentences(self):
        sentences = self.parse_conllu(
            lemma_row(1, "Psy", "pes", "NOUN"),
            lemma_row(2, "bežali", "bežať", "VERB"),
            "",
            lemma_row(1, "Mačky", "mačka", "NOUN"),
            lemma_row(2, "spali", "spať", "VERB"),
        )
        self.assertEqual(
            self.app.filterUdpipeTokens(sentences), ["pes", "bežať", "mačka", "spať"]
        )

    def test_comments_and_incomplete_rows_do_not_supply_lemmas(self):
        sentences = self.parse_conllu(
            "# sent_id = 1",
            lemma_row(1, "Dogs", "dog", "NOUN"),
            "2\tunused\tnot-a-token",
            lemma_row(3, "ran", "run", "VERB"),
        )
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["dog", "run"])

    def test_lemmatizes_components_of_a_multiword_token(self):
        sentences = self.parse_conllu(
            lemma_row("1-2", "zum", "_", "_"),
            lemma_row(1, "zu", "zu", "ADP"),
            lemma_row(2, "dem", "der", "DET"),
            lemma_row(3, "Bahnhof", "Bahnhof", "NOUN"),
        )
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["zu", "der", "bahnhof"])

    def test_empty_node_does_not_introduce_a_word_lemma(self):
        sentences = self.parse_conllu(
            lemma_row(1, "sings", "sing", "VERB"),
            lemma_row("1.1", "dances", "dance", "VERB"),
        )
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["sing"])

    def test_underscore_inside_a_lemma_is_not_a_missing_value(self):
        sentences = self.parse_rows(("NYC", "New_York", "PROPN"))
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["new_york"])

    def test_case_conversion_preserves_combining_diacritics(self):
        sentences = self.parse_rows(("Z\u030cOFIA", "Z\u030cofia", "PROPN"))
        self.assertEqual(self.app.filterUdpipeTokens(sentences), ["z\u030cofia"])


class UdpipeLemmatizationTests(TokenizationTestCase):
    def check_lemmas(self, language, text, expected):
        self.app.selectedLanguage = language
        model_path = self.app.modelPaths[language]
        if not model_path.is_file():
            self.skipTest(f"Missing UDPipe model: {model_path.name}")
        sentences = self.app.parseTextWithUdpipe(text)
        self.assertEqual(self.app.filterUdpipeTokens(sentences), expected)

    def test_slovak_inflected_nouns_and_verb(self):
        self.check_lemmas(
            "Slovak", "Mačky videli psa.", ["mačka", "vidieť", "pes"]
        )

    def test_english_irregular_plural_and_past_tense(self):
        self.check_lemmas(
            "English", "The children saw dogs.", ["the", "child", "see", "dog"]
        )

    def test_german_plural_and_finite_verb(self):
        self.check_lemmas(
            "German", "Hunde laufen. Katzen schlafen.", ["hund", "laufen", "katze", "schlafen"]
        )

    def test_english_single_word_without_final_punctuation(self):
        self.check_lemmas("English", "Dogs", ["dog"])

    def test_slovak_whitespace_only_input_produces_no_lemmas(self):
        self.check_lemmas("Slovak", " \t\r\n ", [])


if __name__ == "__main__":
    unittest.main()
