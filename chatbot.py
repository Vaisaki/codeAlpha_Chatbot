
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq_questions = [
    "What is AI and DS",
    "What is college timing",
    "Where is the library",
    "How to contact HOD",
    "What are placement opportunities"
]

faq_answers = [
    "AI and DS means Artificial Intelligence and Data Science.",
    "College timing is 8:30 AM to 4 PM.",
    "Library is located in Block B.",
    "Contact HOD through department office.",
    "Many companies visit the campus for placements."
]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(faq_questions)

user_question = input("Ask your question: ")

user_vector = vectorizer.transform([user_question])

similarity = cosine_similarity(user_vector, faq_vectors)

best_match = similarity.argmax()

print("\nAnswer:")
print(faq_answers[best_match])