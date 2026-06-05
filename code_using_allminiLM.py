import numpy as np
from sentence_transformers import SentenceTransformer, util

# 1. Initialize the Embedding Model (Downloads locally, runs offline)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Define the FAQ data
faqs = {
    "store_hours": "We are open from 9 AM to 5 PM, Monday to Friday.",
    "return_policy": "Returns are accepted within 30 days with a receipt. Items must be in original condition.",
    "contact_support": "Email us at support@example.com or call 1-800-123-4567.",
    "placing_order": "You can place an order through our website, by calling us, or by sending a message on WhatsApp.",
    "payment_methods": "We accept credit cards, cash on delivery, and UPI payments.",
    "delivery_time": "Delivery usually takes 1 to 3 business days, depending on your location and product availability.",
    "order_tracking": "Once your order is shipped, we will share tracking details with you.",
    "discount_offers": "We regularly offer discounts and special deals. Follow us on social media or check our website for updates.",
    "store_location": "Our store is located at 123 Street, Srinagar, Kashmir."
}

# Extract just the answers into a list
faq_contents = list(faqs.values())

# 3. Pre-compute the embeddings (math vectors) for your FAQs
faq_embeddings = embedding_model.encode(faq_contents)

def answer_query(user_query):
    # Step A: Convert the user's query into a vector
    query_embedding = embedding_model.encode(user_query)
    
    # Step B: Calculate cosine similarity between the query and all FAQs
    # This returns a score from 0.0 to 1.0 (1.0 being a perfect match)
    cosine_scores = util.cos_sim(query_embedding, faq_embeddings)[0]
    
    # Step C: Find the index of the highest scoring FAQ
    best_match_index = np.argmax(cosine_scores)
    best_match_score = cosine_scores[best_match_index].item()
    
    # Step D: Apply a threshold to catch off-topic questions
    # If the confidence score is too low, trigger the fallback message
    # Note: 0.45 is a rough starting threshold; you can tweak this up or down.
    if best_match_score < 0.45:
        return "Sorry, I can only answer about store hours, return policy, or contact support."
        
    # Otherwise, return the exact, hardcoded FAQ string that matched best
    return faq_contents[best_match_index]

# 4. Main Chat Loop
while True:
    user_input = input("Ask a question (or type 'exit' to quit): ")
    if user_input.lower() == 'exit':
        break
    print("Bot:", answer_query(user_input))
