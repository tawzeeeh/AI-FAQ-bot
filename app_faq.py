import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer, util

# 1. Setup the page
st.set_page_config(page_title="Retail FAQ Bot", page_icon="🤖")
st.title("🛍️ Retail FAQ Assistant")
st.write("Ask me about store hours, return policies, or how to contact support!")

# 2. Cache the model so it only loads once per session
@st.cache_resource
def load_model():
    # This will run once and keep the model in memory
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_model()

# 3. Cache the FAQ data and pre-compute embeddings
@st.cache_data
def load_faq_data():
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
    contents = list(faqs.values())
    embeddings = embedding_model.encode(contents)
    return contents, embeddings

faq_contents, faq_embeddings = load_faq_data()

# 4. Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# 5. Display existing chat messages on page reload
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 6. Chat Input and Logic
if user_query := st.chat_input("Ask a question here..."):
    
    # Display the user's message in the UI
    with st.chat_message("user"):
        st.markdown(user_query)
        
    # Save user message to history
    st.session_state.messages.append({"role": "user", "content": user_query})

    # --- Core Processing Logic ---
    query_embedding = embedding_model.encode(user_query)
    cosine_scores = util.cos_sim(query_embedding, faq_embeddings)[0]
    
    best_match_index = np.argmax(cosine_scores)
    best_match_score = cosine_scores[best_match_index].item()
    
    # Threshold check
    if best_match_score < 0.45:
        bot_response = "Sorry, I can only answer about store hours, return policy, or contact support."
    else:
        bot_response = faq_contents[best_match_index]

    # Display the bot's response in the UI
    with st.chat_message("assistant"):
        st.markdown(bot_response)
        
    # Save bot message to history
    st.session_state.messages.append({"role": "assistant", "content": bot_response})