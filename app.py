import re
import os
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
# METİN TEMİZLEME
# ============================================================

def normalize_text(text):
    text = str(text)
    text = text.replace("\ufeff", "")
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_title(text):
    text = normalize_text(text)

    # Baskı / cilt gibi ifadeleri temizle
    text = re.sub(
        r"\b(cilt|volume|vol|edition|ed|baskı)\s*\d*\b",
        "",
        text
    )

    # Sonundaki sayı: "Jane Eyre - 2" gibi
    text = re.sub(
        r"\s*[-–—]\s*\d+\s*$",
        "",
        text
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# KİTAPLARI YÜKLE
# ============================================================

@st.cache_data(show_spinner="📚 Kitaplar hazırlanıyor...")
def load_books():

    csv_path = "books.csv"

    if not os.path.exists(csv_path):
        st.error(
            "❌ books.csv dosyası bulunamadı."
        )
        st.stop()

    try:

        # Öncelikle normal UTF-8
        books = pd.read_csv(
            csv_path,
            dtype=str,
            encoding="utf-8-sig",
            engine="python",
            on_bad_lines="skip"
        )

    except Exception:

        try:

            # Alternatif encoding
            books = pd.read_csv(
                csv_path,
                dtype=str,
                encoding="cp1254",
                engine="python",
                on_bad_lines="skip"
            )

        except Exception as e:

            st.error(
                "❌ books.csv okunamadı."
            )

            st.code(str(e))

            st.stop()

    # Sütun isimlerini temizle
    books.columns = [
        str(column)
        .replace("\ufeff", "")
        .strip()
        for column in books.columns
    ]

    # Gerekli sütunlar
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
            .str.strip()
        )

    # Boş kitap kayıtlarını çıkar
    books = books[
        books["book_title"].str.strip() != ""
    ].copy()

    # Arama alanları
    books["search_title"] = (
        books["book_title"]
        .apply(normalize_title)
    )

    books["search_author"] = (
        books["book_author"]
        .apply(normalize_text)
    )

    books["search_category"] = (
        books["book_category_name"]
        .apply(normalize_text)
    )

    # Öneri metni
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

    return books


books = load_books()


# ============================================================
# AKADEMİK / TEKNİK / EĞİTİM KELİMELERİ
# ============================================================

BAD_WORDS = [

    # Teknik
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
    "economics",
    "software",
    "database",
    "network",
    "construction",
    "mechanics",

    # Eğitim / İngilizce
    "level",
    "ecr",
    "reader",
    "readers",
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
    "graded reader",
    "classic readers",
    "audio cd",
    "downloadable",
    "supporting activities",
    "vocabulary",
    "grammar",

    # Türkçe akademik
    "ders kitabı",
    "dersleri",
    "uygulamaları",
    "uygulama kitabı",
    "mesleki",
    "klinik",
    "tanı rehberi",
    "rehber",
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
    "dictionary",
    "encyclopedia",
    "bibliography",
    "sözlük",
    "ansiklopedi",
    "kaynakça",

    # Teori
    "theory",
    "theoretical",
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

    "level",
    "ecr",
    "reader",
    "readers",
    "retold",
    "retelling",
    "adapted",
    "adaptation",
    "adapted version",
    "simplified",
    "abridged",
    "unabridged",
    "graded",
    "classic reader",
    "classic readers",
    "learning",
    "english",
    "language",
    "teacher",
    "student",
    "workbook",
    "activities",
    "practice",
    "audio cd",
    "downloadable",
    "supporting activities",

    # Türkçe
    "uyarlanmış",
    "uyarlama",
    "sadeleştirilmiş",
    "sadeleştirme",
    "kısaltılmış",
    "çocuklar için",
    "çocuk kitabı",
    "okuma kitabı"
]


# ============================================================
# AKADEMİK PUAN
# ============================================================

def academic_score(row):

    text = (
        normalize_text(row["book_title"])
        + " "
        + normalize_text(row["book_detail"])
    )

    score = 0

    for word in BAD_WORDS:

        if word in text:
            score += 1

    return score


# ============================================================
# UYARLAMA PUANI
# ============================================================

def adaptation_penalty(row):

    text = (
        normalize_text(row["book_title"])
        + " "
        + normalize_text(row["book_detail"])
    )

    score = 0

    for word in ADAPTATION_WORDS:

        if word in text:
            score += 1

    return score


# ============================================================
# KİTAP KALİTE KONTROLÜ
# ============================================================

def is_quality_book(row):

    title = str(row["book_title"]).strip()
    author = str(row["book_author"]).strip()
    detail = str(row["book_detail"]).strip()

    if len(title) < 2:
        return False

    if len(normalize_title(title)) < 2:
        return False

    letter_count = sum(
        char.isalpha()
        for char in title
    )

    if letter_count < 3:
        return False

    if len(title) > 180:
        return False

    if len(detail) < 20 and len(author) < 2:
        return False

    # Akademik kitapları çıkar
    if academic_score(row) >= 2:
        return False

    return True


# ============================================================
# UYARLAMA / İNGİLİZCE ÖĞRENME KİTABI MI?
# ============================================================

def is_adaptation(row):

    title = normalize_text(row["book_title"])
    detail = normalize_text(row["book_detail"])

    text = title + " " + detail

    strong_words = [
        "ecr",
        "graded reader",
        "classic reader",
        "classic readers",
        "retold",
        "retelling",
        "adapted version",
        "simplified version",
        "english learning",
        "language learning",
        "supporting activities",
        "downloadable teacher",
        "audio cd",
        "student activities",
        "workbook"
    ]

    for word in strong_words:

        if word in text:
            return True

    # Başlıkta "Level 1/2/3..." gibi ifadeler
    if re.search(
        r"\blevel\s*\d+\b",
        title
    ):
        return True

    if re.search(
        r"\becr\s*\d+\b",
        title
    ):
        return True

    return False


# ============================================================
# AYNI KİTAPLARI TEKİLLEŞTİR
# ============================================================

def remove_duplicates(df):

    if df.empty:
        return df

    df = df.copy()

    df["dedupe_title"] = (
        df["book_title"]
        .apply(normalize_title)
    )

    df["dedupe_author"] = (
        df["book_author"]
        .apply(normalize_text)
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

st.title("📚 Akıllı Kitap Önerici")

st.write(
    "Okuduğun kitabı yaz, sana gerçekten benzer kitapları bulalım."
)

book_name = st.text_input(
    "📖 Kitap adı",
    placeholder="Örneğin: Jane Eyre"
)


# ============================================================
# ÖNER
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

    search = normalize_title(book_name)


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
            f"❌ '{book_name}' veri setinde bulunamadı."
        )

        st.stop()


    # Açıklaması daha dolu olan kaydı seç
    partial_matches["detail_length"] = (
        partial_matches["book_detail"]
        .str.len()
    )

    partial_matches = (
        partial_matches
        .sort_values(
            "detail_length",
            ascending=False
        )
    )

    selected_index = partial_matches.index[0]

    selected_book = books.loc[selected_index]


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


    # Aynı başlıklı kitapları çıkar
    candidates = candidates[
        candidates["book_title"].apply(
            normalize_title
        ) != selected_title
    ]


    # Kalitesiz kitapları çıkar
    candidates = candidates[
        candidates.apply(
            is_quality_book,
            axis=1
        )
    ].copy()


    # ========================================================
    # UYARLAMA / İNGİLİZCE ÖĞRENME KİTAPLARINI
    # TAMAMEN ÇIKAR
    # ========================================================

    candidates = candidates[
        ~candidates.apply(
            is_adaptation,
            axis=1
        )
    ].copy()


    # Aynı kitapların farklı kayıtlarını çıkar
    candidates = remove_duplicates(
        candidates
    )


    # ========================================================
    # AYNI KATEGORİYİ ÖNCELİKLENDİR
    # ========================================================

    if selected_category:

        same_category = candidates[
            candidates["search_category"]
            == selected_category
        ].copy()

    else:

        same_category = pd.DataFrame()


    if len(same_category) >= 20:

        candidates = same_category


    if len(candidates) < 5:

        st.warning(
            "Bu kitap için yeterli kaliteli "
            "öneri bulunamadı."
        )

        st.stop()


    # ========================================================
    # TF-IDF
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


    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        max_df=0.95
    )


    try:

        matrix = vectorizer.fit_transform(
            texts
        )

    except Exception as e:

        st.error(
            "❌ Kitap benzerliği hesaplanamadı."
        )

        st.code(str(e))

        st.stop()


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
    # UYARLAMA CEZASI
    # ========================================================

    candidates["adaptation_penalty"] = (
        candidates.apply(
            adaptation_penalty,
            axis=1
        )
    )

    candidates["score"] -= (
        candidates["adaptation_penalty"]
        * 0.25
    )


    # ========================================================
    # EDEBİYAT İNCELEMESİ / BİYOGRAFİ CEZASI
    # ========================================================

    literary_bad_words = [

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
        "akademik",
        "academic",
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


    def literary_penalty(row):

        text = (
            normalize_text(row["book_title"])
            + " "
            + normalize_text(row["book_detail"])
        )

        penalty = 0

        for word in literary_bad_words:

            if word in text:
                penalty += 1

        return penalty


    candidates["literary_penalty"] = (
        candidates.apply(
            literary_penalty,
            axis=1
        )
    )


    if "literature" in selected_category:

        candidates["score"] -= (
            candidates["literary_penalty"]
            * 0.10
        )


    # ========================================================
    # SEÇİLEN KİTABIN ADI AÇIKLAMADA GEÇİYORSA CEZA
    # ========================================================

    title_words = [
        word
        for word in selected_title.split()
        if len(word) >= 4
    ]


    def title_mention_penalty(row):

        text = (
            normalize_text(row["book_title"])
            + " "
            + normalize_text(row["book_detail"])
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


    candidates.loc[
        candidates["search_title"]
        != selected_title,
        "score"
    ] -= (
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
            normalize_text(row["book_title"])
            + " "
            + normalize_text(row["book_detail"])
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


    if len(candidates) == 0:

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
            f"### 📖 {book['book_title']}"
        )


        if book["book_author"].strip():

            st.write(
                f"**Yazar:** "
                f"{book['book_author']}"
            )


        if book["book_category_name"].strip():

            st.write(
                f"**Kategori:** "
                f"{book['book_category_name']}"
            )


        if book["book_detail"].strip():

            detail = book["book_detail"]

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