# --------------------------------------------------
# TEST VECTOR SEARCH
# --------------------------------------------------
#
# Verifies ChromaDB retrieves the destination
# fact when asked where the Titanic was headed.
#

from api import search_vectors


def test_destination_search():

    results = search_vectors(
        "Where was the Titanic headed?"
    )

    combined_results = " ".join(results)

    assert "New York City" in combined_results