package dev.langchain4j.model.gpullama3.api;

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.ModelProvider;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.chat.listener.ChatModelListener;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.request.ChatRequestParameters;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.PartialThinking;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;

import java.io.BufferedReader;
import java.io.StringReader;
import java.net.URI;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicBoolean;

import static dev.langchain4j.model.ModelProvider.OTHER;

public class GPULlama3APIStreamingChatModel extends GPULlama3APIBaseChatModel implements StreamingChatModel {

    public GPULlama3APIStreamingChatModel(GPULlama3APIStreamingChatModelBuilder builder) {
        init(builder);
    }

    @Override
    public void doChat(ChatRequest chatRequest, StreamingChatResponseHandler handler) {
        try {
            // Extract messages from ChatRequest
            String userMessage = extractUserMessage(chatRequest.messages());
            String systemMessage = extractSystemMessage(chatRequest.messages());

            if (userMessage == null || userMessage.trim().isEmpty()) {
                handler.onError(new IllegalArgumentException("User message cannot be empty"));
                return;
            }

            // Use parameters from request or fallback to defaults
            ChatRequestParameters params = chatRequest.parameters();
            Double requestTemperature = params.temperature() != null ? params.temperature() : defaultRequestParameters.temperature();
            Double requestTopP = params.topP() != null ? params.topP() : defaultRequestParameters.topP();
            Integer requestMaxTokens = params.maxOutputTokens() != null ? params.maxOutputTokens() : defaultRequestParameters.maxOutputTokens();
            Long requestSeed = null;

            // Handle GPULlama3-specific parameters
            if (params instanceof GPULlama3ChatRequestParameters gpuParams) {
                requestSeed = gpuParams.seed();
            }

            // Build JSON request body
            String requestBody = buildJsonRequest(userMessage, systemMessage, requestTemperature, requestTopP, requestMaxTokens, requestSeed);

            // Make direct HTTP call
            CompletableFuture.runAsync(() -> {
                try {
                    HttpRequest httpRequest = HttpRequest.newBuilder()
                            .uri(URI.create(baseUrl + "/chat/stream"))
                            .header("Content-Type", "application/json")
                            .header("Accept", "text/event-stream")
                            .POST(HttpRequest.BodyPublishers.ofString(requestBody))
                            .build();

                    HttpResponse<String> response = httpClient.send(httpRequest, HttpResponse.BodyHandlers.ofString());

                    if (response.statusCode() == 200) {
                        processStreamingResponse(response.body(), handler);
                    } else {
                        handler.onError(new RuntimeException("HTTP " + response.statusCode() + ": " + response.body()));
                    }

                } catch (Exception e) {
                    handler.onError(e);
                }
            });

        } catch (Exception e) {
            handler.onError(e);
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

    private void processStreamingResponse(String responseBody, StreamingChatResponseHandler handler) {
        try (BufferedReader reader = new BufferedReader(new StringReader(responseBody))) {
            StringBuilder fullResponse = new StringBuilder();
            StringBuilder thinkingContent = new StringBuilder();
            AtomicBoolean inThinking = new AtomicBoolean(false);
            String line;

            while ((line = reader.readLine()) != null) {
                if (line.startsWith("data:")) {
                    String token = line.substring(5);

                    if ("[DONE]".equals(token)) {
                        AiMessage.Builder messageBuilder = AiMessage.builder()
                                .text(fullResponse.toString().trim());

                        if (returnThinking && thinkingContent.length() > 0) {
                            messageBuilder.thinking(thinkingContent.toString().trim());
                        }

                        ChatResponse chatResponse = ChatResponse.builder()
                                .aiMessage(messageBuilder.build())
                                .build();

                        handler.onCompleteResponse(chatResponse);
                        break;
                    } else {
                        // Handle thinking
                        if (returnThinking && handleThinkingToken(token, thinkingContent, inThinking, handler)) {
                            continue;
                        }

                        // Regular token
                        fullResponse.append(token);
                        handler.onPartialResponse(token);
                    }
                }
            }
        } catch (Exception e) {
            handler.onError(e);
        }
    }

    private boolean handleThinkingToken(String token, StringBuilder thinkingContent, AtomicBoolean inThinking, StreamingChatResponseHandler handler) {
        try {
            if (token.contains("<think>")) {
                inThinking.set(true);
                int thinkIndex = token.indexOf("<think>");
                if (thinkIndex + 7 < token.length()) {
                    String afterThink = token.substring(thinkIndex + 7);
                    thinkingContent.append(afterThink);
                    handler.onPartialThinking(new PartialThinking(afterThink));
                }
                return true;
            }

            if (token.contains("</think>")) {
                int endThinkIndex = token.indexOf("</think>");
                if (endThinkIndex > 0) {
                    String beforeEndThink = token.substring(0, endThinkIndex);
                    thinkingContent.append(beforeEndThink);
                    handler.onPartialThinking(new PartialThinking(beforeEndThink));
                }
                inThinking.set(false);
                return true;
            }

            if (inThinking.get()) {
                thinkingContent.append(token);
                handler.onPartialThinking(new PartialThinking(token));
                return true;
            }

            return false;
        } catch (Exception e) {
            return false;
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

    public static GPULlama3APIStreamingChatModelBuilder builder() {
        return new GPULlama3APIStreamingChatModelBuilder();
    }

    public static class GPULlama3APIStreamingChatModelBuilder extends Builder<GPULlama3APIStreamingChatModel, GPULlama3APIStreamingChatModelBuilder> {

        @Override
        protected GPULlama3APIStreamingChatModelBuilder self() {
            return this;
        }

        @Override
        public GPULlama3APIStreamingChatModel build() {
            return new GPULlama3APIStreamingChatModel(this);
        }
    }
}