import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# SAYFA AYARLARI
# ============================================================

st.set_page_config(
    page_title="Akıllı Kitap Önerici",
    page_icon="📚",
    layout="centered"
)


# ============================================================
# DOSYA YOLU
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "books.csv"


# ============================================================
# METİN TEMİZLEME
# ============================================================

def fix_encoding(text):
    """
    CSV'de BiliÅŸsel gibi bozuk Türkçe karakterler
    varsa mümkün olduğunca düzeltir.
    """

    if text is None:
        return ""

    text = str(text)

    mojibake_markers = [
        "Ã",
        "Ä",
        "Å",
        "Æ",
        "â",
        "ð",
        "�"
    ]

    if any(marker in text for marker in mojibake_markers):

        try:
            repaired = text.encode(
                "latin1"
            ).decode(
                "utf-8"
            )

            return repaired

        except (UnicodeEncodeError, UnicodeDecodeError):
            pass

    return text


def normalize_text(text):

    text = fix_encoding(text)

    text = str(text).lower().strip()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text


def normalize_title(text):

    text = normalize_text(text)

    # Baskı / cilt / edition gibi ifadeleri temizle
    text = re.sub(
        r"\b(cilt|volume|vol|edition|ed|baskı)\s*\d*\b",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# CSV OKUMA
# ============================================================

@st.cache_data(show_spinner=False)
def load_books():

    if not CSV_FILE.exists():

        st.error(
            f"❌ books.csv bulunamadı.\n\n"
            f"Aranan konum:\n{CSV_FILE}"
        )

        st.stop()

    # Farklı encoding ihtimallerini sırayla dene
    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1254",
        "windows-1254",
        "latin1"
    ]

    books = None
    last_error = None

    for encoding in encodings:

        try:

            books = pd.read_csv(
                CSV_FILE,
                dtype=str,
                encoding=encoding,
                engine="python",
                on_bad_lines="skip"
            )

            if books is not None and len(books) > 0:
                break

        except Exception as error:

            last_error = error
            books = None

    if books is None or books.empty:

        st.error(
            "❌ books.csv okunamadı.\n\n"
            f"Son hata: {last_error}"
        )

        st.stop()

    # --------------------------------------------------------
    # GEREKLİ SÜTUNLAR
    # --------------------------------------------------------

    required_columns = [
        "book_title",
        "book_author",
        "book_category_name",
        "book_detail"
    ]

    for column in required_columns:

        if column not in books.columns:

            books[column] = ""

        books[column] = (
            books[column]
            .fillna("")
            .astype(str)
            .map(fix_encoding)
            .str.strip()
        )

    # --------------------------------------------------------
    # BOŞ BAŞLIKLARI ÇIKAR
    # --------------------------------------------------------

    books = books[
        books["book_title"].str.strip() != ""
    ].copy()

    # --------------------------------------------------------
    # ARAMA SÜTUNLARI
    # --------------------------------------------------------

    books["search_title"] = (
        books["book_title"]
        .map(normalize_title)
    )

    books["search_author"] = (
        books["book_author"]
        .map(normalize_text)
    )

    books["search_category"] = (
        books["book_category_name"]
        .map(normalize_text)
    )

    # --------------------------------------------------------
    # ÖNERİ METNİ
    # --------------------------------------------------------

    books["recommendation_text"] = (
        books["book_title"]
        + " "
        + books["book_title"]
        + " "
        + books["book_author"]
        + " "
        + books["book_category_name"]
        + " "
        + books["book_detail"]
    )

    return books.reset_index(drop=True)


books = load_books()


# ============================================================
# AKADEMİK / TEKNİK KELİMELER
# ============================================================

BAD_WORDS = [

    # İngilizce teknik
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
    "clinical",
    "diagnosis",
    "anatomy",
    "software",
    "database",
    "network",
    "construction",
    "mechanics",

    # Akademik
    "research",
    "academic",
    "theory",
    "theoretical",
    "thesis",
    "analysis",
    "bibliography",
    "dictionary",
    "encyclopedia",

    # İngilizce öğrenme / eğitim
    "workbook",
    "activity book",
    "practice book",
    "teacher",
    "teachers",
    "student",
    "students",
    "supporting activities",
    "downloadable",
    "audio cd",
    "vocabulary",
    "grammar",
    "language learning",
    "english learning",

    # Türkçe akademik
    "ders kitabı",
    "uygulama kitabı",
    "mesleki",
    "klinik",
    "tanı rehberi",
    "teknik",
    "teknikleri",
    "mühendislik",
    "istatistik",
    "muhasebe",
    "finans",
    "hukuk",
    "tez",
    "bilimsel",
    "araştırma",
    "analizleri",
    "yapısal analiz",
    "modelleme",
    "semiyoloji",
    "anatomi",

    # Referans
    "sözlük",
    "ansiklopedi",
    "kaynakça",

    # Teori
    "teori",
    "teorik",
    "kuram",
    "kuramsal",

    # Biyografi / inceleme
    "biography",
    "biyografi",
    "biyografik",
    "memoir",
    "inceleme",
    "eleştiri",
    "elestiri",
    "criticism",
    "literary criticism"
]


# ============================================================
# UYARLAMA / EĞİTİM KELİMELERİ
# ============================================================

ADAPTATION_WORDS = [

    "ecr",
    "reader",
    "readers",
    "retold",
    "adapted",
    "adaptation",
    "simplified",
    "abridged",
    "unabridged",
    "graded",
    "classic reader",
    "classic readers",
    "level",
    "levels",
    "learning",
    "language learning",
    "english learning",
    "teacher",
    "teachers",
    "student",
    "students",
    "workbook",
    "activity book",
    "activities",
    "practice book",
    "audio cd",
    "downloadable",
    "supporting activities"
]


# ============================================================
# EDEBİYAT İNCELEMESİ / BİYOGRAFİ
# ============================================================

LITERARY_BAD_WORDS = [

    "biyografi",
    "biyografik",
    "biography",
    "memoir",
    "inceleme",
    "eleştiri",
    "elestiri",
    "criticism",
    "literary criticism",
    "teori",
    "teorik",
    "theory",
    "academic",
    "akademik",
    "rehber",
    "guide",
    "ders kitabı",
    "textbook",
    "araştırma",
    "research",
    "tez",
    "thesis",
    "sözlük",
    "dictionary",
    "ansiklopedi",
    "encyclopedia",
    "analiz",
    "analysis"
]


# ============================================================
# KELİME SAYMA
# ============================================================

def count_words(text, words):

    text = normalize_text(text)

    count = 0

    for word in words:

        if word in text:
            count += 1

    return count


# ============================================================
# AKADEMİK PUAN
# ============================================================

def academic_score(row):

    text = (
        normalize_text(row["book_title"])
        + " "
        + normalize_text(row["book_detail"])
    )

    return count_words(
        text,
        BAD_WORDS
    )


# ============================================================
# UYARLAMA PUANI
# ============================================================

def adaptation_score(row):

    title = normalize_text(
        row["book_title"]
    )

    detail = normalize_text(
        row["book_detail"]
    )

    title_score = count_words(
        title,
        ADAPTATION_WORDS
    )

    detail_score = count_words(
        detail,
        ADAPTATION_WORDS
    )

    return (
        title_score * 3
        + detail_score
    )


# ============================================================
# KİTAP KALİTE KONTROLÜ
# ============================================================

def is_quality_book(row):

    title = str(
        row["book_title"]
    ).strip()

    author = str(
        row["book_author"]
    ).strip()

    detail = str(
        row["book_detail"]
    ).strip()

    normalized_title = normalize_title(
        title
    )

    # Başlık yoksa
    if len(title) < 2:
        return False

    # Çok kısa başlık
    if len(normalized_title) < 2:
        return False

    # En az 3 harf
    letter_count = sum(
        char.isalpha()
        for char in title
    )

    if letter_count < 3:
        return False

    # Aşırı uzun başlıklar genellikle ürün açıklaması
    if len(title) > 180:
        return False

    # Hiç açıklaması / yazarı olmayan kayıtlar
    if (
        len(detail) < 20
        and len(author) < 2
    ):
        return False

    # Çok fazla akademik işaret
    if academic_score(row) >= 2:
        return False

    # --------------------------------------------------------
    # ECR / READER / LEVEL GİBİ KİTAPLARI ÇIKAR
    # --------------------------------------------------------

    adaptation = adaptation_score(row)

    title_normalized = normalize_text(
        title
    )

    # Başlıkta doğrudan eğitim / uyarlama varsa kesin çıkar
    strong_adaptation_words = [
        "ecr",
        "reader",
        "readers",
        "level",
        "retold",
        "adapted",
        "adaptation",
        "simplified",
        "abridged",
        "graded reader",
        "classic reader",
        "workbook",
        "activity book",
        "practice book",
        "english learning"
    ]

    for word in strong_adaptation_words:

        if word in title_normalized:
            return False

    # Açıklamada çok fazla eğitim işareti varsa çıkar
    if adaptation >= 4:
        return False

    return True


# ============================================================
# AYNI KİTAPLARI TEKİLLEŞTİR
# ============================================================

def remove_duplicates(df):

    if df.empty:
        return df

    df = df.copy()

    df["dedupe_title"] = (
        df["book_title"]
        .map(normalize_title)
    )

    df["dedupe_author"] = (
        df["book_author"]
        .map(normalize_text)
    )

    df["dedupe_key"] = (
        df["dedupe_title"]
        + "||"
        + df["dedupe_author"]
    )

    df["detail_length"] = (
        df["book_detail"]
        .fillna("")
        .str.len()
    )

    # Açıklaması daha dolu olan kaydı tut
    df = (
        df.sort_values(
            "detail_length",
            ascending=False
        )
        .drop_duplicates(
            subset=["dedupe_key"],
            keep="first"
        )
    )

    df = df.drop(
        columns=[
            "dedupe_title",
            "dedupe_author",
            "dedupe_key",
            "detail_length"
        ],
        errors="ignore"
    )

    return df


# ============================================================
# ARAYÜZ
# ============================================================

st.title(
    "📚 Akıllı Kitap Önerici"
)

st.write(
    "Okuduğun kitabı yaz, sana gerçekten "
    "benzer kitapları bulalım."
)

book_name = st.text_input(
    "📖 Kitap adı",
    placeholder="Örneğin: Jane Eyre"
)


# ============================================================
# ÖNERİ
# ============================================================

if st.button(
    "✨ Bana kitap öner",
    use_container_width=True
):

    if not book_name.strip():

        st.warning(
            "Lütfen bir kitap adı yaz."
        )

        st.stop()

    search = normalize_title(
        book_name
    )

    # ========================================================
    # KİTABI BUL
    # ========================================================

    exact_matches = books[
        books["search_title"] == search
    ].copy()

    if exact_matches.empty:

        partial_matches = books[
            books["search_title"].str.contains(
                search,
                na=False,
                regex=False
            )
        ].copy()

    else:

        partial_matches = exact_matches

    if partial_matches.empty:

        st.error(
            f"❌ '{book_name}' "
            "veri setinde bulunamadı."
        )

        st.stop()

    # Açıklaması en dolu kaydı seç
    partial_matches["detail_length"] = (
        partial_matches["book_detail"]
        .fillna("")
        .str.len()
    )

    partial_matches = (
        partial_matches
        .sort_values(
            "detail_length",
            ascending=False
        )
    )

    selected_index = (
        partial_matches.index[0]
    )

    selected_book = books.loc[
        selected_index
    ]

    st.success(
        f"📖 Seçilen kitap: "
        f"{selected_book['book_title']}"
    )

    selected_title = normalize_title(
        selected_book["book_title"]
    )

    selected_author = normalize_text(
        selected_book["book_author"]
    )

    selected_category = normalize_text(
        selected_book["book_category_name"]
    )


    # ========================================================
    # ADAYLARI HAZIRLA
    # ========================================================

    candidates = books.copy()

    # Seçilen kitabı çıkar
    candidates = candidates[
        candidates.index != selected_index
    ]

    # Aynı başlığı çıkar
    candidates = candidates[
        candidates["search_title"]
        != selected_title
    ]

    # Kalitesiz kitapları çıkar
    candidates = candidates[
        candidates.apply(
            is_quality_book,
            axis=1
        )
    ].copy()

    # Aynı kitapların farklı kayıtlarını tekilleştir
    candidates = remove_duplicates(
        candidates
    )


    # ========================================================
    # AYNI KATEGORİ
    # ========================================================

    if selected_category:

        same_category = candidates[
            candidates["search_category"]
            == selected_category
        ].copy()

    else:

        same_category = pd.DataFrame()


    # Aynı kategoride yeterince kitap varsa
    # sadece o kategori üzerinden öner
    if len(same_category) >= 20:

        candidates = same_category

    elif len(same_category) >= 5:

        # Önce aynı kategori
        # sonra diğer kategoriler
        other_candidates = candidates[
            candidates["search_category"]
            != selected_category
        ].copy()

        candidates = pd.concat(
            [
                same_category,
                other_candidates
            ],
            ignore_index=True
        )


    if len(candidates) < 5:

        st.warning(
            "Bu kitap için yeterli kaliteli "
            "öneri bulunamadı."
        )

        st.stop()


    # ========================================================
    # TF-IDF METİNLERİ
    # ========================================================

    selected_text = (
        selected_book["book_title"]
        + " "
        + selected_book["book_title"]
        + " "
        + selected_book["book_author"]
        + " "
        + selected_book["book_category_name"]
        + " "
        + selected_book["book_detail"]
    )

    texts = (
        [selected_text]
        + candidates[
            "recommendation_text"
        ].tolist()
    )


    # ========================================================
    # TF-IDF
    # ========================================================

    vectorizer = TfidfVectorizer(
        max_features=40000,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(
        texts
    )


    # ========================================================
    # BENZERLİK
    # ========================================================

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    )[0]

    candidates = candidates.copy()

    candidates["similarity"] = similarity

    candidates["score"] = (
        candidates["similarity"]
    )


    # ========================================================
    # AYNI YAZAR BONUSU
    # ========================================================

    if selected_author:

        same_author = (
            candidates["search_author"]
            == selected_author
        )

        candidates.loc[
            same_author,
            "score"
        ] += 0.25


    # ========================================================
    # AYNI KATEGORİ BONUSU
    # ========================================================

    if selected_category:

        same_category_mask = (
            candidates["search_category"]
            == selected_category
        )

        candidates.loc[
            same_category_mask,
            "score"
        ] += 0.08


    # ========================================================
    # AÇIKLAMASI DOLU KİTAP BONUSU
    # ========================================================

    candidates["detail_length"] = (
        candidates["book_detail"]
        .fillna("")
        .str.len()
    )

    candidates.loc[
        candidates["detail_length"] >= 100,
        "score"
    ] += 0.03


    # ========================================================
    # UYARLAMA / EĞİTİM CEZASI
    # ========================================================

    candidates["adaptation_penalty"] = (
        candidates.apply(
            adaptation_score,
            axis=1
        )
    )

    # Eğitim / ECR / Reader vb.
    # sonuçları çok ciddi aşağı çek
    candidates["score"] -= (
        candidates["adaptation_penalty"]
        * 0.25
    )


    # ========================================================
    # EDEBİYAT İNCELEMESİ / BİYOGRAFİ CEZASI
    # ========================================================

    if "literature" in selected_category:

        def literary_penalty(row):

            text = (
                normalize_text(
                    row["book_title"]
                )
                + " "
                + normalize_text(
                    row["book_detail"]
                )
            )

            return count_words(
                text,
                LITERARY_BAD_WORDS
            )

        candidates["literary_penalty"] = (
            candidates.apply(
                literary_penalty,
                axis=1
            )
        )

        candidates["score"] -= (
            candidates["literary_penalty"]
            * 0.15
        )


    # ========================================================
    # SEÇİLEN KİTABIN BAŞLIĞI
    # AÇIKLAMADA GEÇİYORSA CEZA
    # ========================================================

    title_words = [
        word
        for word in selected_title.split()
        if len(word) >= 4
    ]

    def title_mention_penalty(row):

        text = (
            normalize_text(
                row["book_title"]
            )
            + " "
            + normalize_text(
                row["book_detail"]
            )
        )

        count = 0

        for word in title_words:

            if word in text:
                count += 1

        return count

    candidates["title_mention"] = (
        candidates.apply(
            title_mention_penalty,
            axis=1
        )
    )

    candidates["score"] -= (
        candidates["title_mention"]
        * 0.12
    )


    # ========================================================
    # YAZARIN ADI AÇIKLAMADA GEÇİYORSA
    # ========================================================

    selected_author_words = [
        word
        for word in selected_author.split()
        if len(word) > 3
    ]

    def author_in_text(row):

        text = (
            normalize_text(
                row["book_title"]
            )
            + " "
            + normalize_text(
                row["book_detail"]
            )
        )

        matches = 0

        for word in selected_author_words:

            if word in text:
                matches += 1

        return matches

    candidates["author_mentions"] = (
        candidates.apply(
            author_in_text,
            axis=1
        )
    )

    candidates.loc[
        candidates["search_author"]
        != selected_author,
        "score"
    ] -= (
        candidates["author_mentions"]
        * 0.03
    )


    # ========================================================
    # ÇOK DÜŞÜK BENZERLİKLERİ ÇIKAR
    # ========================================================

    candidates = candidates[
        candidates["similarity"] >= 0.03
    ].copy()


    if candidates.empty:

        st.warning(
            "Bu kitap için yeterince benzer "
            "kitap bulunamadı."
        )

        st.stop()


    # ========================================================
    # SON SIRALAMA
    # ========================================================

    recommendations = (
        candidates
        .sort_values(
            [
                "score",
                "similarity"
            ],
            ascending=False
        )
        .head(10)
    )


    # ========================================================
    # SONUÇLAR
    # ========================================================

    st.subheader(
        "📚 Sana önerdiklerimiz"
    )


    shown = 0

    for _, book in recommendations.iterrows():

        st.markdown(
            f"### 📖 "
            f"{book['book_title']}"
        )

        if book["book_author"].strip():

            st.write(
                f"**Yazar:** "
                f"{book['book_author']}"
            )

        if book[
            "book_category_name"
        ].strip():

            st.write(
                f"**Kategori:** "
                f"{book['book_category_name']}"
            )

        if book["book_detail"].strip():

            detail = book[
                "book_detail"
            ]

            if len(detail) > 300:

                detail = (
                    detail[:300]
                    + "..."
                )

            st.write(detail)

        st.divider()

        shown += 1

        if shown >= 5:
            break

