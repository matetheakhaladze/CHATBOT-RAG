# main.py

import streamlit as st
import os
import shutil
from tempfile import NamedTemporaryFile

# იმპორტი ჩვენი მოდულებიდან
from src.document_processor import process_documents, DATA_DIR
from src.vector_store import get_or_create_vector_store, VECTOR_STORE_PATH
from src.chatbot import create_rag_chain, process_query

def main():
    """მთავარი ფუნქცია Streamlit UI-სთვის."""
    
    st.set_page_config(page_title="Legal Document RAG Chatbot", layout="wide")
    st.title("📚 Legal Document Assistant (LangChain RAG)")

    # --- 1. სესიის მდგომარეობების ინიციალიზაცია ---
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "data_processed" not in st.session_state:
        st.session_state.data_processed = False

    # --- 2. დოკუმენტების დამუშავების გვერდითი პანელი (Sidebar) ---
    with st.sidebar:
        st.header("Upload & Process Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX files",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True
        )

        # შევამოწმოთ არსებობს თუ არა უკვე ვექტორული ბაზა
        vector_store_exists = os.path.exists(VECTOR_STORE_PATH)
        
        if vector_store_exists and not st.session_state.data_processed:
            st.success("Vector Store already exists. Click 'Load/Reload RAG' to start chatting.")
        
        # ღილაკი დოკუმენტების დამუშავებისთვის
        if st.button("Load/Reload RAG System"):
            if not uploaded_files and not vector_store_exists:
                st.warning("Please upload files or ensure data/sample_documents is populated.")
                return

            with st.spinner("Processing documents and building vector store..."):
                
                # ატვირთული ფაილების შენახვა data/sample_documents-ში
                if uploaded_files:
                    # ჯერ წავშალოთ ძველი ფაილები
                    if os.path.exists(DATA_DIR):
                        shutil.rmtree(DATA_DIR)
                    os.makedirs(DATA_DIR, exist_ok=True)
                    
                    # შევინახოთ ახალი ატვირთული ფაილები
                    for uploaded_file in uploaded_files:
                        file_path = os.path.join(DATA_DIR, uploaded_file.name)
                        # Save the uploaded file to the designated directory
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                
                try:
                    # 1. დოკუმენტების დამუშავება (ჩატვირთვა და დაყოფა)
                    chunks = process_documents()
                    
                    # 2. ვექტორული ბაზის შექმნა ან ჩატვირთვა
                    vector_store = get_or_create_vector_store(chunks)
                    
                    # 3. RAG ჯაჭვის ინიციალიზაცია
                    st.session_state.rag_chain = create_rag_chain(vector_store)
                    st.session_state.data_processed = True
                    
                    st.success("RAG System is ready! Ask your legal questions.")
                    
                except Exception as e:
                    st.error(f"Error initializing RAG system: {e}")
                    st.session_state.rag_chain = None
                    st.session_state.data_processed = False
    
    
    # --- 3. Chat Interface ---
    
    if st.session_state.rag_chain is None and st.session_state.data_processed is False:
        st.info("Please load or upload documents in the sidebar to start chatting.")
        return

    # აჩვენე საუბრის ისტორია
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # მომხმარებლის ინფუთი
    if prompt := st.chat_input("Ask a legal question based on your documents..."):
        
        # დაამატე მომხმარებლის შეკითხვა ისტორიაში
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        # გამოაჩინე მომხმარებლის შეკითხვა
        with st.chat_message("user"):
            st.markdown(prompt)

        # მიიღე პასუხი
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # გამოიძახე RAG ჯაჭვი
                    answer, sources = process_query(st.session_state.rag_chain, prompt)
                    
                    # პასუხის ფორმატირება
                    source_text = " ".join([f"**{s}**" for s in sources])
                    full_response = f"{answer}\n\n---\n\n**Sources Found:** {source_text}"
                    
                    st.markdown(full_response)
                    
                    # დაამატე ასისტენტის პასუხი ისტორიაში
                    st.session_state.chat_history.append({"role": "assistant", "content": full_response})

                except Exception as e:
                    error_message = f"An error occurred: {e}"
                    st.error(error_message)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_message})


if __name__ == "__main__":
    main()