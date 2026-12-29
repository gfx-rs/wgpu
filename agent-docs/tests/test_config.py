import pytest

from agent_docs import config


def test_the_list_of_the_docs_is_valid():
    assert len(config.load()) > 20


@pytest.mark.parametrize(
    "doc",
    [
        'repo = "o/r"',
        'urls = ["p"]\nrepo = "o/r"\nref = "main"',
        'repo = "o/r/x"\nref = "main"',
        "urls = []",
        'urls = ["p"]\nref = "main"',
        'urls = ["http://a.example/s.pdf"]',
        'urls = ["https://a.example/s.pdf"]\nmirrors = { "https://a" = "http://b" }',
        'urls = ["https://a.example/s.pdf", "https://b.example/s.pdf"]',
        'urls = ["https://a.example/s.txt"]',
        'sdk = ["A.h"]\nrepo = "o/r"\nref = "main"',
        'sdk = ["A.h"]\npaths = ["a/**"]',
        'sdk = ["../A.h"]',
        'sdk = ["/etc/*"]',
        'apple = ["metal/**"]\nsdk = ["A.h"]',
        'apple = ["metal"]',
        'apple = ["**/mtldevice"]',
        'apple = ["metal/MTLDevice/**"]',
    ],
)
def test_a_doc_needs_one_valid_source(doc):
    with pytest.raises(ValueError, match="doc d"):
        config.load(f'[[doc]]\nname = "d"\ndescription = "D"\n{doc}\n')
