import io
import numpy as np
from .database import get_connection

# Default threshold (tune later)
DEFAULT_SIMILARITY_THRESHOLD = 0.65


# 🔥 Cosine similarity
def _cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()

    if a.size == 0 or b.size == 0:
        return -1.0

    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)

    if a_norm == 0 or b_norm == 0:
        return -1.0

    return float(np.dot(a, b) / (a_norm * b_norm))


# 🔐 Safe serialization (NO pickle)
def _serialize_embedding(embedding):
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(embedding, dtype=np.float32), allow_pickle=False)
    return buffer.getvalue()


# 🔐 Safe deserialization
def _deserialize_embedding(blob):
    buffer = io.BytesIO(blob)
    buffer.seek(0)
    return np.load(buffer, allow_pickle=False)


# ➤ Add person
def add_person(name, person_type):
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            'INSERT INTO persons (name, "type") VALUES (?, ?)',
            (name, person_type)
        )
        conn.commit()
        return cursor.lastrowid

    except Exception as e:
        print(f"Error adding person: {e}")
        return None

    finally:
        conn.close()


# ➤ Save embedding
def save_embedding(person_id, embedding):
    conn = get_connection()
    cursor = conn.cursor()

    try:
        embedding_bytes = _serialize_embedding(embedding)

        cursor.execute(
            "INSERT INTO embeddings (person_id, embedding) VALUES (?, ?)",
            (person_id, embedding_bytes)
        )

        conn.commit()

    except Exception as e:
        print(f"Error saving embedding: {e}")

    finally:
        conn.close()


# 🔥 MAIN MATCH FUNCTION (ADVANCED)
def find_match(embedding, person_type="criminal", similarity_threshold=None):
    
    similarity_threshold = (
        DEFAULT_SIMILARITY_THRESHOLD
        if similarity_threshold is None
        else similarity_threshold
    )

    conn = get_connection()
    cursor = conn.cursor()

    try:
        # ⚡ limit added for performance
        cursor.execute("""
            SELECT p.id, p.name, e.embedding
            FROM persons p
            JOIN embeddings e ON p.id = e.person_id
            WHERE p."type" = ?
            LIMIT 1000
        """, (person_type,))

        results = cursor.fetchall()

        if not results:
            return None

        person_similarities = {}

        # 🔁 Compare with all embeddings
        for person_id, name, emb_blob in results:
            stored_embedding = _deserialize_embedding(emb_blob)

            similarity = _cosine_similarity(embedding, stored_embedding)

            key = (person_id, name)

            if key not in person_similarities:
                person_similarities[key] = []

            person_similarities[key].append(similarity)

        # 🔥 Aggregate per person
        best_person = None
        best_score = -1.0

        for (person_id, name), sims in person_similarities.items():
            
            max_sim = max(sims)
            mean_sim = float(np.mean(sims))

            # 🔥 hybrid scoring (best + stability)
            final_score = 0.7 * max_sim + 0.3 * mean_sim

            if final_score > best_score:
                best_score = final_score
                best_person = {
                    "id": person_id,
                    "name": name,
                    "type": person_type,
                    "similarity": float(final_score),
                    "distance": float(1.0 - final_score),
                }

        print(f"Best similarity: {best_score:.4f}")  # debug

        if best_person is None or best_score < similarity_threshold:
            return None

        return best_person

    except Exception as e:
        print(f"Error finding match: {e}")
        return None

    finally:
        conn.close()

def get_person_by_name(name):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            'SELECT id, name, "type" FROM persons WHERE name = ? COLLATE NOCASE',
            (name,)
        )
        row = cursor.fetchone()
        if row:
            return {"id": row[0], "name": row[1], "type": row[2]}
        return None
    except Exception as e:
        print(f"Error fetching person: {e}")
        return None
    finally:
        conn.close()        

