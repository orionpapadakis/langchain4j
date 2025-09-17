package dev.langchain4j.model.gpullama3.api;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.ModelProvider;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.request.ChatRequestParameters;
import dev.langchain4j.model.chat.response.ChatResponse;

import java.net.URI;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.List;

import static dev.langchain4j.model.ModelProvider.OTHER;

public class GPULlama3APIChatModel extends GPULlama3APIBaseChatModel implements ChatModel {

    private static final ObjectMapper objectMapper = new ObjectMapper();

    public GPULlama3APIChatModel(GPULlama3APIChatModelBuilder builder) {
        init(builder);
    }

    @Override
    public ChatResponse doChat(ChatRequest chatRequest) {
        try {
            String userMessage = extractUserMessage(chatRequest.messages());
            String systemMessage = extractSystemMessage(chatRequest.messages());

            if (userMessage == null || userMessage.trim().isEmpty()) {
                throw new IllegalArgumentException("User message cannot be empty");
            }

            ChatRequestParameters params = chatRequest.parameters();
            Double requestTemperature = params.temperature() != null ? params.temperature() : defaultRequestParameters.temperature();
            Double requestTopP = params.topP() != null ? params.topP() : defaultRequestParameters.topP();
            Integer requestMaxTokens = params.maxOutputTokens() != null ? params.maxOutputTokens() : defaultRequestParameters.maxOutputTokens();
            Long requestSeed = null;

            if (params instanceof GPULlama3ChatRequestParameters gpuParams) {
                requestSeed = gpuParams.seed();
            }

            String requestBody = buildJsonRequest(userMessage, systemMessage, requestTemperature, requestTopP, requestMaxTokens, requestSeed);

            HttpRequest httpRequest = HttpRequest.newBuilder()
                    .uri(URI.create(baseUrl + "/chat"))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(requestBody))
                    .build();

            HttpResponse<String> response = httpClient.send(httpRequest, HttpResponse.BodyHandlers.ofString());

            if (response.statusCode() == 200) {
                String responseText = extractResponse(response.body());
                return ChatResponse.builder()
                        .aiMessage(AiMessage.from(responseText))
                        .build();
            } else {
                throw new RuntimeException("HTTP " + response.statusCode() + ": " + response.body());
            }
        } catch (Exception e) {
            throw new RuntimeException("Failed to execute chat request", e);
        }
    }

    private String buildJsonRequest(String message, String systemMessage, Double temperature, Double topP, Integer maxTokens, Long seed) {
        StringBuilder json = new StringBuilder();
        json.append("{");
        json.append("\"message\":\"").append(escapeJson(message)).append("\"");

        if (systemMessage != null && !systemMessage.trim().isEmpty()) {
            json.append(",\"systemMessage\":\"").append(escapeJson(systemMessage)).append("\"");
        }
        if (temperature != null) {
            json.append(",\"temperature\":").append(temperature);
        }
        if (topP != null) {
            json.append(",\"topP\":").append(topP);
        }
        if (maxTokens != null) {
            json.append(",\"maxTokens\":").append(maxTokens);
        }
        if (seed != null) {
            json.append(",\"seed\":").append(seed);
        }

        json.append("}");
        return json.toString();
    }

    private String extractResponse(String json) {
        try {
            // Use Jackson for robust JSON parsing
            JsonNode jsonNode = objectMapper.readTree(json);
            JsonNode responseNode = jsonNode.get("response");
            return responseNode != null ? responseNode.asText() : "";
        } catch (Exception e) {
            // Fallback to simple parsing if Jackson fails
            int start = json.indexOf("\"response\":\"");
            if (start == -1) return "";
            start += 12;

            int end = start;
            boolean escaped = false;
            while (end < json.length()) {
                char c = json.charAt(end);
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    break;
                }
                end++;
            }

            if (end > start && end < json.length()) {
                return unescapeJson(json.substring(start, end));
            }
            return "";
        }
    }

    private String escapeJson(String str) {
        if (str == null) return "";
        return str.replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t");
    }

    private String unescapeJson(String str) {
        if (str == null) return "";
        return str.replace("\\\"", "\"")
                .replace("\\n", "\n")
                .replace("\\r", "\r")
                .replace("\\t", "\t")
                .replace("\\\\", "\\");
    }

    @Override
    public GPULlama3ChatRequestParameters defaultRequestParameters() {
        return defaultRequestParameters;
    }

    @Override
    public List<ChatModelListener> listeners() {
        return listeners;
    }

    @Override
    public ModelProvider provider() {
        return OTHER;
    }

    public static GPULlama3APIChatModelBuilder builder() {
        return new GPULlama3APIChatModelBuilder();
    }

    public static class GPULlama3APIChatModelBuilder extends Builder<GPULlama3APIChatModel, GPULlama3APIChatModelBuilder> {

        @Override
        protected GPULlama3APIChatModelBuilder self() {
            return this;
        }

        @Override
        public GPULlama3APIChatModel build() {
            return new GPULlama3APIChatModel(this);
        }
    }
}