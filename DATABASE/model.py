from .database import get_connection

def create_tables():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("PRAGMA foreign_keys = ON")
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE COLLATE NOCASE NOT NULL,
            "type" TEXT NOT NULL CHECK ("type" IN ('criminal', 'normal')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            embedding BLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (person_id) REFERENCES persons (id) ON DELETE CASCADE,
            UNIQUE(person_id, embedding)
        )
    """)
    
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_person_type ON persons("type")')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_embeddings_person_id ON embeddings(person_id)')
    
    conn.commit()
    conn.close()
    
    print("✅ Database tables created with constraints and indexes")