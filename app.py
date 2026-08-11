import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Kitap Önerici",
    page_icon="📚"
)


# --------------------------------------------------
# KİTAPLARI YÜKLE
# --------------------------------------------------

@st.cache_data
def load_books():

    books = pd.read_csv(
        "books.csv",
        dtype=str,
        engine="python"
    )

    columns = [
        "book_title",
        "book_author",
        "book_category_name",
        "book_detail"
    ]

    for column in columns:

        if column not in books.columns:
            books[column] = ""

        books[column] = (
            books[column]
            .fillna("")
            .astype(str)
        )

    # Arama için küçük harfe çevir
    books["search_title"] = (
        books["book_title"]
        .str.lower()
        .str.strip()
    )

    books["search_author"] = (
        books["book_author"]
        .str.lower()
        .str.strip()
    )

    books["search_category"] = (
        books["book_category_name"]
        .str.lower()
        .str.strip()
    )

    return books


books = load_books()


# --------------------------------------------------
# KİTAP METNİ
# --------------------------------------------------

books["recommendation_text"] = (
    books["book_title"] + " " +
    books["book_title"] + " " +
    books["book_author"] + " " +
    books["book_category_name"] + " " +
    books["book_detail"]
)


# --------------------------------------------------
# ARAYÜZ
# --------------------------------------------------

st.title("📚 Akıllı Kitap Önerici")

st.write(
    "Okuduğun kitabı yaz, sana benzer kitapları bulalım."
)


book_name = st.text_input(
    "📖 Kitap adı",
    placeholder="Örneğin: Jane Eyre"
)


# --------------------------------------------------
# ÖNERİ
# --------------------------------------------------

if st.button("✨ Bana kitap öner"):

    if not book_name.strip():

        st.warning("Lütfen bir kitap adı yaz.")
        st.stop()


    search = book_name.lower().strip()


    # --------------------------------------------------
    # KİTABI BUL
    # --------------------------------------------------

    exact_matches = books[
        books["search_title"] == search
    ]


    if exact_matches.empty:

        partial_matches = books[
            books["search_title"].str.contains(
                search,
                na=False,
                regex=False
            )
        ]

    else:

        partial_matches = exact_matches


    if partial_matches.empty:

        st.error(
            "Bu kitap veri setinde bulunamadı."
        )

        st.stop()


    # İlk eşleşen kitap
    selected_index = partial_matches.index[0]

    selected_book = books.loc[selected_index]


    st.success(
        f"📖 Seçilen kitap: {selected_book['book_title']}"
    )


    # --------------------------------------------------
    # KATEGORİYİ BELİRLE
    # --------------------------------------------------

    selected_category = (
        selected_book["search_category"]
    )


    # --------------------------------------------------
    # SADECE AYNI KATEGORİ
    # --------------------------------------------------

    candidates = books[
        books["search_category"] == selected_category
    ].copy()


    # --------------------------------------------------
    # SEÇİLEN KİTABI ÇIKAR
    # --------------------------------------------------

    candidates = candidates[
        candidates.index != selected_index
    ]


    # --------------------------------------------------
    # AYNI BAŞLIKLI KİTAPLARI ÇIKAR
    # --------------------------------------------------

    selected_title = (
        selected_book["search_title"]
    )


    candidates = candidates[
        candidates["search_title"] != selected_title
    ]


    # --------------------------------------------------
    # İNGİLİZCE AKADEMİK / TEKNİK KİTAPLARI
    # FİLTRELEMEK İÇİN BASİT KELİME FİLTRESİ
    # --------------------------------------------------

    unwanted_words = [
        "textbook",
        "manual",
        "handbook",
        "engineering",
        "management",
        "finance",
        "accounting",
        "chemistry",
        "biology",
        "physics",
        "mathematics",
        "statistics",
        "programming",
        "algorithm",
        "research",
        "clinical",
        "diagnosis",
        "anatomy",
        "law",
        "economics"
    ]


    def looks_academic(title, detail):

        text = (
            str(title) + " " +
            str(detail)
        ).lower()

        score = 0

        for word in unwanted_words:

            if word in text:
                score += 1

        return score >= 2


    # Literature kategorisinde bile
    # aşırı akademik görünenleri azalt
    candidates = candidates[
        ~candidates.apply(
            lambda row: looks_academic(
                row["book_title"],
                row["book_detail"]
            ),
            axis=1
        )
    ]


    # --------------------------------------------------
    # YETERLİ KİTAP VAR MI?
    # --------------------------------------------------

    if len(candidates) < 5:

        st.warning(
            "Bu kategori için yeterli uygun kitap bulunamadı."
        )

        st.stop()


    # --------------------------------------------------
    # TF-IDF
    # --------------------------------------------------

    texts = pd.concat(
        [
            pd.Series(
                [selected_book["recommendation_text"]]
            ),
            candidates["recommendation_text"]
        ],
        ignore_index=True
    )


    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2
    )


    matrix = vectorizer.fit_transform(texts)


    # --------------------------------------------------
    # BENZERLİK
    # --------------------------------------------------

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    )[0]


    candidates = candidates.copy()

    candidates["similarity"] = similarity


    # --------------------------------------------------
    # EN BENZER 20
    # --------------------------------------------------

    recommendations = (
        candidates
        .sort_values(
            "similarity",
            ascending=False
        )
        .head(20)
    )


    # --------------------------------------------------
    # SONUÇLAR
    # --------------------------------------------------

    st.subheader(
        "📚 Sana önerdiklerimiz"
    )


    shown = 0


    for _, book in recommendations.iterrows():

        st.markdown(
            f"### 📖 {book['book_title']}"
        )


        if book["book_author"].strip():

            st.write(
                f"**Yazar:** {book['book_author']}"
            )


        if book["book_category_name"].strip():

            st.write(
                f"**Kategori:** {book['book_category_name']}"
            )


        if book["book_detail"].strip():

            detail = book["book_detail"]

            if len(detail) > 300:

                detail = (
                    detail[:300] +
                    "..."
                )

            st.write(detail)


        st.divider()


        shown += 1


        if shown >= 5:
            break
