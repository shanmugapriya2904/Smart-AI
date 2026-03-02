import streamlit as st
from hybrid_retriever import hybrid_search, is_noise

st.set_page_config(page_title="Smart IT Helpdesk RAG System")

st.title("💻 Smart IT Helpdesk RAG System")
st.write("Ask internal IT troubleshooting questions.")

query = st.text_input("Enter your IT question:")

if st.button("Search"):

    if not query.strip():
        st.warning("Please enter a question.")
    
    elif is_noise(query):
        st.error("🚫 This system handles only internal IT support questions.")
    
    else:
        results, embed_time, search_time, total_time = hybrid_search(query)

        if not results:
            st.error("❌ No reliable answer found. Please contact IT support.")
        else:
            st.success("🔎 Top Matching Results")

            for r in results:
                st.markdown("---")
                st.markdown(f"**Rank:** {r['rank']}")
                st.markdown(f"**Source:** {r['source']}")
                st.markdown(f"**Chunk ID:** {r['chunk_id']}")
                st.markdown(f"**Confidence:** {r['confidence']}%")
                st.write(r["text"])

        st.markdown("---")
        st.subheader("⏱ Performance Metrics")
        st.write(f"Embedding Time: {round(embed_time, 4)} sec")
        st.write(f"Search Time: {round(search_time, 4)} sec")
        st.write(f"Total Response Time: {round(total_time, 4)} sec")