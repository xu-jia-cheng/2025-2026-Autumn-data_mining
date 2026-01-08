import streamlit as st
import chromadb
from chromadb.config import Settings
import time
import os

# Import config variables including the global map
from config import (
    CHROMA_DATA_PATH, COLLECTION_NAME, EMBEDDING_DIM,
    MAX_ARTICLES_TO_INDEX, TOP_K, id_to_doc_map
)

@st.cache_resource
def get_chroma_client():
    """Initializes and returns a ChromaDB client instance."""
    try:
        st.write(f"Initializing ChromaDB client with data path: {CHROMA_DATA_PATH}")
        # Ensure the directory for the data file exists
        os.makedirs(os.path.dirname(CHROMA_DATA_PATH), exist_ok=True)
        # The client connects to the local file specified
        client = chromadb.PersistentClient(path=CHROMA_DATA_PATH)
        st.success("ChromaDB client initialized!")
        return client
    except Exception as e:
        st.error(f"Failed to initialize ChromaDB client: {e}")
        return None

@st.cache_resource
def setup_chroma_collection(_client, force_recreate=False):
    """Ensures the specified collection exists and is set up correctly in ChromaDB."""
    if not _client:
        st.error("ChromaDB client not available.")
        return False
    try:
        collection_name = COLLECTION_NAME
        dim = EMBEDDING_DIM

        # If force_recreate is True, delete existing collection first
        if force_recreate:
            try:
                _client.delete_collection(name=collection_name)
                st.write(f"Deleted existing collection: '{collection_name}'.")
            except Exception:
                pass  # Collection doesn't exist, that's fine

        # Check if collection exists
        try:
            collection = _client.get_collection(name=collection_name)
            st.write(f"Found existing collection: '{collection_name}'.")
            # Get current count
            count = collection.count()
            st.write(f"Collection '{collection_name}' ready. Current entity count: {count}")
        except Exception:
            # Collection doesn't exist, create it
            st.write(f"Collection '{collection_name}' not found. Creating...")
            collection = _client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "l2"}  # Using L2 distance
            )
            st.write(f"Collection '{collection_name}' created.")

        return True # Indicate collection is ready

    except Exception as e:
        st.error(f"Error setting up ChromaDB collection '{COLLECTION_NAME}': {e}")
        return False


def index_data_if_needed(client, data, embedding_model):
    """Checks if data needs indexing and performs it using ChromaDB."""
    global id_to_doc_map # Modify the global map

    if not client:
        st.error("ChromaDB client not available for indexing.")
        return False

    collection_name = COLLECTION_NAME
    
    # Get the collection
    try:
        collection = client.get_collection(name=collection_name)
        current_count = collection.count()
    except Exception:
        st.write(f"Could not retrieve collection, attempting to (re)setup collection.")
        if not setup_chroma_collection(client):
            return False
        collection = client.get_collection(name=collection_name)
        current_count = 0

    st.write(f"Entities currently in ChromaDB collection '{collection_name}': {current_count}")

    data_to_index = data[:MAX_ARTICLES_TO_INDEX] # Limit data for demo
    needed_count = 0
    docs_for_embedding = []
    ids_to_insert = []
    temp_id_map = {} # Build a temporary map first

    # Prepare data
    with st.spinner("Preparing data for indexing..."):
        for i, doc in enumerate(data_to_index):
             title = doc.get('title', '') or ""
             abstract = doc.get('abstract', '') or ""
             content = f"Title: {title}\nAbstract: {abstract}".strip()
             if not content:
                 continue

             doc_id = str(i) # ChromaDB uses string IDs
             needed_count += 1
             temp_id_map[doc_id] = {
                 'title': title, 'abstract': abstract, 'content': content
             }
             docs_for_embedding.append(content)
             ids_to_insert.append(doc_id)

    if current_count < needed_count and docs_for_embedding:
        st.warning(f"Indexing required ({current_count}/{needed_count} documents found). This may take a while...")

        st.write(f"Embedding {len(docs_for_embedding)} documents...")
        with st.spinner("Generating embeddings..."):
            start_embed = time.time()
            embeddings = embedding_model.encode(docs_for_embedding, show_progress_bar=True)
            end_embed = time.time()
            st.write(f"Embedding took {end_embed - start_embed:.2f} seconds.")

        st.write("Inserting data into ChromaDB...")
        with st.spinner("Inserting..."):
            try:
                start_insert = time.time()
                # ChromaDB uses add() method
                collection.add(
                    ids=ids_to_insert,
                    embeddings=embeddings.tolist(),
                    metadatas=[{"title": temp_id_map[doc_id]['title'][:100]} for doc_id in ids_to_insert],
                    documents=docs_for_embedding
                )
                end_insert = time.time()
                st.success(f"Successfully indexed {len(ids_to_insert)} documents. Insert took {end_insert - start_insert:.2f} seconds.")
                # Update the global map ONLY after successful insertion
                id_to_doc_map.update(temp_id_map)
                return True
            except Exception as e:
                st.error(f"Error inserting data into ChromaDB: {e}")
                return False
    elif current_count >= needed_count:
        st.write("Data count suggests indexing is complete.")
        # Populate the global map if it's empty but indexing isn't needed
        if not id_to_doc_map:
            id_to_doc_map.update(temp_id_map)
        return True
    else: # No docs_for_embedding found
         st.error("No valid text content found in the data to index.")
         return False


def search_similar_documents(client, query, embedding_model):
    """Searches ChromaDB for documents similar to the query."""
    if not client or not embedding_model:
        st.error("ChromaDB client or embedding model not available for search.")
        return [], []

    collection_name = COLLECTION_NAME
    try:
        query_embedding = embedding_model.encode([query])[0]
        
        # Get the collection
        collection = client.get_collection(name=collection_name)
        
        # Search
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=TOP_K
        )
        
        # Extract results
        if results and results['ids'] and results['ids'][0]:
            retrieved_ids = results['ids'][0]
            distances = results.get('distances', [[]])[0] if 'distances' in results else None
            return retrieved_ids, distances
        else:
            return [], []
            
    except Exception as e:
        st.error(f"Error searching ChromaDB: {e}")
        return [], []


def recreate_collection(_client):
    """Force recreates the collection without caching. Used for reindexing."""
    if not _client:
        st.error("ChromaDB client not available.")
        return False
    try:
        collection_name = COLLECTION_NAME
        
        # Delete existing collection
        try:
            _client.delete_collection(name=collection_name)
            st.write(f"Deleted existing collection: '{collection_name}'.")
        except Exception:
            pass  # Collection doesn't exist, that's fine
        
        # Create new collection
        st.write(f"Creating new collection: '{collection_name}'...")
        collection = _client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "l2"}
        )
        st.write(f"Collection '{collection_name}' created successfully.")
        return True
        
    except Exception as e:
        st.error(f"Error recreating collection '{COLLECTION_NAME}': {e}")
        return False