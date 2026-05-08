package com.devworks.controller;

import com.devworks.service.RagService;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import org.springframework.ai.document.Document;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/v1/rag")
public class RagController {

  private final RagService ragService;

  public RagController(RagService ragService) {
    this.ragService = ragService;
  }

  /**
   * Endpoint to "teach" the AI new information. Post a list of strings to be embedded and stored in
   * pgvector.
   */
  @PostMapping("/ingest")
  public ResponseEntity<String> ingestData(@RequestBody List<String> texts) {
    List<Document> documents = texts.stream().map(Document::new).collect(Collectors.toList());

    ragService.loadDocs(documents);
    return ResponseEntity.status(HttpStatus.CREATED)
        .body("Successfully ingested " + texts.size() + " documents into pgvector.");
  }

  /**
   * Endpoint to ask a question. The service will retrieve context from pgvector and generate an
   * answer via Llama 3.2.
   */
  @GetMapping("/ask")
  public ResponseEntity<Map<String, String>> askQuestion(
      @RequestParam(value = "query") String query) {
    String answer = ragService.ask(query);
    return ResponseEntity.ok(
        Map.of(
            "question", query,
            "answer", answer));
  }
}
