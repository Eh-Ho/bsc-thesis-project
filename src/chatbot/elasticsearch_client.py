from elasticsearch import Elasticsearch, helpers

class ElasticSearchClient:
    def __init__(self, host, username, password):
        """Initialize Elasticsearch client with given settings."""
        self.es = Elasticsearch(
            hosts=[host],
            http_auth=(username, password),
            verify_certs=False
        )
        try:
            client_info = self.es.info()
            print('Connected to Elasticsearch!')
            print(client_info)
        except Exception as e:
            print('Error connecting to Elasticsearch:', e)

    def create_index(self, index_name, embedding_dim):
        """Create an index with mappings, including custom analyzers for Persian text."""
        settings = {
            "settings": {
                "analysis": {
                    "analyzer": {
                        "persian_analyzer": {
                            "type": "custom",
                            "tokenizer": "standard",
                            "filter": ["lowercase", "persian_normalization", "persian_stop"]
                        }
                    },
                    "filter": {
                        "persian_normalization": {
                            "type": "persian_normalization"
                        },
                        "persian_stop": {
                            "type": "stop",
                            "stopwords": "_persian_"
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "Meta_Data": {
                        "type": "text",
                        "analyzer": "persian_analyzer"
                    },
                    "Abstract": {
                        "type": "text",
                        "analyzer": "persian_analyzer"
                    },
                    "Embedding": {
                        "type": "dense_vector",
                        "dims": embedding_dim
                    }
                }
            }
        }
        try:
            if self.es.indices.exists(index=index_name):
                self.es.indices.delete(index=index_name)
                print(f'Index {index_name} deleted successfully.')
            self.es.indices.create(index=index_name, body=settings)
            print(f'Index {index_name} created successfully.')
        except Exception as e:
            print('Error creating index:', e)

    def insert_document(self, index_name, document):
        """Insert a single document into the specified index."""
        return self.es.index(index=index_name, document=document)

    def insert_documents(self, index_name, documents):
        """Insert multiple documents into the specified index."""
        for document in documents:
            self.insert_document(index_name, document)

    def bm25_search(self, index_name, query, size):
        """Perform a BM25 search on the specified index."""
        search_query = {
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["Meta_Data", "Abstract"]
                }
            },
            "size": size
        }

        try:
            res = self.es.search(index=index_name, body=search_query)
            return [
                {
                    'id': hit['_id'],
                    'elastic_bm25_score': hit['_score'],
                    **hit['_source']
                } for hit in res['hits']['hits']
            ]
        except Exception as e:
            print('Error during BM25 search:', e)
            return []

    def knn_search(self, index_name, query_embedding, k, num_candidates):
        """Perform a KNN search on the specified index."""
        search_query = {
            "knn": {
                "field": "Embedding",
                "query_vector": query_embedding,
                "num_candidates": num_candidates,
                "k": k
            }
        }

        try:
            res = self.es.search(index=index_name, body=search_query)
            return [
                {
                    'id': hit['_id'],
                    'elastic_knn_score': hit['_score'],
                    **hit['_source']
                } for hit in res['hits']['hits']
            ]
        except Exception as e:
            print('Error during KNN search:', e)
            return []

    def hybrid_search(self, index_name, query, query_embedding, size, k, num_candidates=30):
        """Perform a hybrid search combining BM25 and KNN results."""
        bm25_results = self.bm25_search(index_name, query, size=size)
        knn_results = self.knn_search(index_name, query_embedding, k=k, num_candidates=num_candidates)
        print(f"KNN Results: {knn_results}")
        print(f"BM25 Results: {bm25_results}")

        bm25_ids = {hit['id'] for hit in bm25_results}
        knn_ids = {hit['id'] for hit in knn_results}

        common_ids = bm25_ids.intersection(knn_ids)
        common_results = [hit for hit in bm25_results if hit['id'] in common_ids]
        print(f"Common Results: {common_results}")
        return common_results

    def delete_index(self, index_name):
        """Delete the specified index."""
        try:
            return self.es.indices.delete(index=index_name, ignore=[400, 404])
        except Exception as e:
            print('Error deleting index:', e)

    def bulk_index_documents(self, index_name, documents):
        """Bulk index documents into Elasticsearch."""
        actions = [
            {
                "_index": index_name,
                "_id": doc['Id'],
                "_source": doc
            }
            for doc in documents
        ]
        try:
            helpers.bulk(self.es, actions, chunk_size=500)
            print(f'Successfully indexed {len(documents)} documents.')
        except Exception as e:
            print('Error during bulk indexing:', e)