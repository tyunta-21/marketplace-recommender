from src.text import normalize


def test_apostrophes_unified():
    for raw in ["O‘zbekiston", "Oʻzbekiston", "O'zbekiston", "O`zbekiston", "O’zbekiston"]:
        assert normalize(raw) == "o'zbekiston"


def test_cyrillic_translit():
    assert normalize("Ўзбекистон") == "o'zbekiston"
    assert normalize("Қишлоқ хўжалиги") == "qishloq xo'jaligi"
    assert normalize("ер") == "yer"
    assert normalize("ғалла") == "g'alla"


def test_punctuation_and_quotes():
    assert normalize('Smartfon "Samsung", 128GB!') == "smartfon samsung 128gb"
    assert normalize("ma’lumot") == "ma'lumot"
    assert normalize("'qo'shtirnoq'") == "qo'shtirnoq"


def test_empty():
    assert normalize(None) == "" and normalize("  ") == ""
