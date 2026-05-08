package com.devworks.service;

import java.util.List;
import java.util.stream.Collectors;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Service;

@Service
public class RagService {
  private final ChatClient chatClient;
  private final VectorStore vectorStore;

  public RagService(ChatClient.Builder builder, VectorStore vectorStore) {
    this.chatClient = builder.build();
    this.vectorStore = vectorStore;
  }

  // 1. Ingest Data
  public void loadDocs(List<Document> documents) {
    vectorStore.add(documents);
  }

  // 2. Query with Retrieval
  public String ask(String query) {
    SearchRequest request =
        SearchRequest.builder()
            .query("What are the project goals?")
            .topK(3)
            .similarityThreshold(0.7) // Only high-quality matches
            .build();
    List<Document> similarDocs = vectorStore.similaritySearch(request);

    String content = similarDocs.stream().map(Document::getText).collect(Collectors.joining("\n"));

    return chatClient
        .prompt()
        .user(
            u ->
                u.text("Answer using this context: {context}. Question: {question}")
                    .param("context", content)
                    .param("question", query))
        .call()
        .content();
  }
}
