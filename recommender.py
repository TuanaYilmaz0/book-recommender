import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

# Kitap verisini yükle
books = pd.read_csv(
    "books.csv",
    dtype=str,
    engine="python"
)
# Eksik değerleri doldur
books["book_title"] = books["book_title"].fillna("")
books["book_author"] = books["book_author"].fillna("")
books["book_category_name"] = books["book_category_name"].fillna("")
books["book_detail"] = books["book_detail"].fillna("")

# Kitap hakkında kullanacağımız metni oluştur
books["text"] = (
    books["book_title"] + " " +
    books["book_author"] + " " +
    books["book_category_name"] + " " +
    books["book_detail"]
)

print("Kitaplar hazırlanıyor...")

# Metinleri sayısal verilere dönüştür
vectorizer = TfidfVectorizer(
    max_features=50000
)

tfidf_matrix = vectorizer.fit_transform(books["text"])

print("Kitaplar hazır!")
print("Toplam kitap:", len(books))


# Öneri sistemi
model = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

model.fit(tfidf_matrix)


def recommend(book_name, number_of_recommendations=5):

    # Kitabı ara
    matches = books[
        books["book_title"].str.contains(
            book_name,
            case=False,
            na=False
        )
    ]

    if matches.empty:
        print("\n❌ Bu kitap bulunamadı.")
        return

    # İlk eşleşen kitabı al
    book_index = matches.index[0]

    # Seçilen kitaba en yakın kitapları bul
    distances, indices = model.kneighbors(
        tfidf_matrix[book_index],
        n_neighbors=number_of_recommendations + 1
    )

    print("\n📚 Sana önerilen kitaplar:\n")

    count = 0

    for distance, index in zip(distances[0], indices[0]):

        # Kendi kitabımızı gösterme
        if index == book_index:
            continue

        title = books.iloc[index]["book_title"]
        author = books.iloc[index]["book_author"]

        print(f"{count + 1}. {title} - {author}")

        count += 1

        if count == number_of_recommendations:
            break


# Kullanıcıdan kitap al
book_name = input("\nOkuduğun kitabın adını yaz: ")

recommend(book_name)