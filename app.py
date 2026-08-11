import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


st.set_page_config(
    page_title="Kitap Önerici",
    page_icon="📚"
)


@st.cache_data
def load_books():

    books = pd.read_csv(
        "books.csv",
        dtype=str,
        engine="python"
    )

    for column in [
        "book_title",
        "book_author",
        "book_category_name",
        "book_detail"
    ]:
        books[column] = books[column].fillna("")

    books["text"] = (
        books["book_title"] + " " +
        books["book_author"] + " " +
        books["book_category_name"] + " " +
        books["book_detail"]
    )

    return books


@st.cache_resource
def create_model(books):

    vectorizer = TfidfVectorizer(
        max_features=50000
    )

    tfidf_matrix = vectorizer.fit_transform(
        books["text"]
    )

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )

    model.fit(tfidf_matrix)

    return tfidf_matrix, model


books = load_books()
tfidf_matrix, model = create_model(books)


st.title("📚 Kitap Önerici")

st.write(
    "Okuduğun kitabın adını yaz, sana benzer kitapları önerelim."
)


# Kitap arama
book_name = st.text_input(
    "📖 Kitap adı",
    placeholder="Örneğin: Franz Kafka - Dönüşüm"
)


if st.button("✨ Bana kitap öner"):

    if not book_name.strip():

        st.warning("Lütfen bir kitap adı yaz.")

    else:

        matches = books[
            books["book_title"].str.contains(
                book_name,
                case=False,
                na=False,
                regex=False
            )
        ]

        if matches.empty:

            st.error("Bu kitap bulunamadı.")

        else:

            book_index = matches.index[0]

            st.success(
                f"Bulunan kitap: {books.iloc[book_index]['book_title']}"
            )

            distances, indices = model.kneighbors(
                tfidf_matrix[book_index],
                n_neighbors=6
            )

            st.subheader("📚 Sana önerilen kitaplar")

            count = 0

            for distance, index in zip(
                distances[0],
                indices[0]
            ):

                if index == book_index:
                    continue

                title = books.iloc[index]["book_title"]
                author = books.iloc[index]["book_author"]

                st.write(
                    f"**{count + 1}. {title}**"
                )

                if author:
                    st.caption(
                        f"Yazar: {author}"
                    )

                count += 1

                if count == 5:
                    break