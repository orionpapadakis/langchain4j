package dev.langchain4j.model.gpullama3;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.ToolExecutionResultMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.internal.Json;
import dev.langchain4j.internal.JsonSchemaElementUtils;
import dev.langchain4j.model.chat.request.ChatRequest;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.Consumer;
import org.beehive.gpullama3.api.ChatContent;
import org.beehive.gpullama3.api.ChatRole;
import org.beehive.gpullama3.api.GenerationEvent;
import org.beehive.gpullama3.api.GenerationRequest;
import org.beehive.gpullama3.api.GenerationResult;
import org.beehive.gpullama3.api.GenerationSession;
import org.beehive.gpullama3.api.LocalModel;
import org.beehive.gpullama3.api.LocalModels;
import org.beehive.gpullama3.api.ModelOptions;
import org.beehive.gpullama3.api.TextGenerationModel;
import org.beehive.gpullama3.api.ToolSpec;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Abstract base class for GPULlama3 chat models.
 *
 * <p>Migrated to the engine's public façade (GPULlama3 T12.9a). It previously reached into the
 * engine's internals — {@code ModelLoader}, {@code State}, {@code ChatFormat}, {@code Sampler},
 * {@code TornadoVMMasterPlan} — and assembled the prompt itself. All of that is now the engine's:
 *
 * <ul>
 *   <li>{@code LocalModels.load} replaces {@code ModelLoader} and the manual GPU-plan lifecycle,
 *       so there is no {@code Cleaner} over a TornadoVM plan any more — closing the model closes
 *       what it owns;</li>
 *   <li>a {@code GenerationSession} replaces the shared {@code State} and the hand-managed
 *       {@code promptTokens} history;</li>
 *   <li>{@code ChatMessage}/{@code ToolSpec} replace {@code ChatFormat} encoding, so chat
 *       templating is the model's business rather than this class's;</li>
 *   <li>{@code GenerationEvent} replaces the {@code IntConsumer} of raw token ids.</li>
 * </ul>
 *
 * <p>The conversation is still sent whole on every request, which is what LangChain4j hands us.
 * The session reuses the encoded prefix when one request extends the last, so that costs nothing
 * beyond the first turn.
 */
abstract class GPULlama3BaseModel implements AutoCloseable {
    private static final Logger log = LoggerFactory.getLogger(GPULlama3BaseModel.class);

    private LocalModel model;

    /**
     * One session for the model's life, created on first use.
     *
     * <p><b>Not one per request.</b> On the accelerator path a session builds its own execution
     * plan, and a plan holds its own device copy of the weights, so a session per request exhausts
     * device memory within a few calls — measured, as a {@code TornadoOutOfMemoryException} on the
     * third case of the inherited suite. The conversation is sent whole every time regardless, and
     * the session reuses the encoded prefix when one request extends the last.
     */
    private GenerationSession session;
    private Integer maxTokens;
    private Double temperature;
    private Double topP;
    private Integer seed;
    private boolean closed = false;

    public void init(Path modelPath, Double temperature, Double topP, Integer seed, Integer maxTokens, Boolean onGPU) {
        this.maxTokens = maxTokens;
        this.temperature = temperature;
        this.topP = topP;
        this.seed = seed;

        // The engine decides host versus device from the backend, and CPU is a real choice rather
        // than a fallback. Anything non-CPU means the accelerator path.
        ModelOptions options = ModelOptions.builder()
                .contextLength(maxTokens)
                .backend(onGPU ? org.beehive.gpullama3.runtime.backend.BackendId.CUDA
                        : org.beehive.gpullama3.runtime.backend.BackendId.CPU)
                .build();
        try {
            this.model = LocalModels.load(modelPath, options);
        } catch (IOException e) {
            throw new RuntimeException("Failed to load model from " + modelPath, e);
        }
    }

    public LocalModel getModel() {
        return model;
    }

    /**
     * Generates a chat response.
     *
     * @param request the request, whose messages are the whole conversation
     * @param onEvent receives one ordered event per emitted completion token — its id and the text
     *                it completed — or {@code null} for a non-streaming call
     */
    public GenerationResult modelResponse(ChatRequest request, Consumer<GenerationEvent> onEvent) {
        List<ToolSpecification> tools = request.toolSpecifications();

        GenerationRequest.Builder builder = GenerationRequest.builder()
                .messages(toEngineMessages(request.messages()))
                .maxNewTokens(maxTokens)
                .temperature(temperature.floatValue())
                .topP(topP.floatValue());
        if (seed != null) {
            builder.seed(seed);
        }
        if (!tools.isEmpty()) {
            builder.tools(toEngineTools(tools));
        }
        if (onEvent != null) {
            builder.onEvent(onEvent);
        }

        return session().generate(builder.build());
    }

    private synchronized GenerationSession session() {
        if (session == null) {
            session = ((TextGenerationModel) model).newSession();
        }
        return session;
    }

    /**
     * The conversation, in the engine's vocabulary.
     *
     * <p>A straight translation. What used to live here — where tool JSON goes, which stop-token
     * set applies, how a family opens a turn — is the engine's, and this class no longer has an
     * opinion about any of it.
     */
    private static List<org.beehive.gpullama3.api.ChatMessage> toEngineMessages(
            List<ChatMessage> messages) {
        List<org.beehive.gpullama3.api.ChatMessage> converted = new ArrayList<>(messages.size());
        for (ChatMessage message : messages) {
            if (message instanceof UserMessage user) {
                converted.add(org.beehive.gpullama3.api.ChatMessage.of(
                        ChatRole.USER, user.singleText()));
            } else if (message instanceof SystemMessage system) {
                converted.add(org.beehive.gpullama3.api.ChatMessage.of(
                        ChatRole.SYSTEM, system.text()));
            } else if (message instanceof AiMessage ai) {
                converted.add(toAssistantMessage(ai));
            } else if (message instanceof ToolExecutionResultMessage toolResult) {
                converted.add(new org.beehive.gpullama3.api.ChatMessage(
                        ChatRole.TOOL,
                        List.of(new ChatContent.ToolResult(
                                toolResult.id() == null ? generateCallId() : toolResult.id(),
                                toolResult.toolName(),
                                unwrapToolResult(toolResult.text())))));
            }
        }
        return converted;
    }

    private static org.beehive.gpullama3.api.ChatMessage toAssistantMessage(AiMessage ai) {
        List<ChatContent> content = new ArrayList<>();
        if (ai.text() != null && !ai.text().isEmpty()) {
            content.add(new ChatContent.Text(ai.text()));
        }
        if (ai.hasToolExecutionRequests()) {
            ai.toolExecutionRequests().forEach(tool -> content.add(new ChatContent.ToolCall(
                    tool.id() == null ? generateCallId() : tool.id(),
                    tool.name(),
                    tool.arguments() == null ? "{}" : tool.arguments())));
        }
        if (content.isEmpty()) {
            // An assistant turn with neither text nor calls still has to say something to the
            // template; an empty string is what it used to encode to.
            content.add(new ChatContent.Text(""));
        }
        return new org.beehive.gpullama3.api.ChatMessage(ChatRole.ASSISTANT, content);
    }

    /**
     * The tool specifications, in the engine's vocabulary.
     *
     * <p>The parameter schema is serialized exactly as this adapter serialized it before the
     * migration — {@code JsonSchemaElementUtils.toMap} through {@code Json.toJson}, with a null
     * description omitted rather than rendered as an empty string. A hand-written serializer was
     * tried and is not worth the risk: what a model does with a tool definition is sensitive to its
     * exact text, and this is the text that has been producing correct calls.
     */
    private static List<ToolSpec> toEngineTools(List<ToolSpecification> tools) {
        List<ToolSpec> specs = new ArrayList<>(tools.size());
        for (ToolSpecification tool : tools) {
            Map<String, Object> parameters = tool.parameters() == null
                    ? Map.of("type", "object", "properties", Map.of())
                    : JsonSchemaElementUtils.toMap(tool.parameters());
            specs.add(new ToolSpec(
                    tool.name(),
                    tool.description() == null ? "" : tool.description(),
                    Json.toJson(parameters)));
        }
        return specs;
    }

    private static String unwrapToolResult(String text) {
        if (text == null) {
            return "";
        }
        if (text.startsWith("\"")) {
            try {
                return Json.fromJson(text, String.class);
            } catch (RuntimeException ignored) {
                // The result is not a JSON string literal; pass it through unchanged.
            }
        }
        return text;
    }

    protected static String generateCallId() {
        return "call_" + Long.toUnsignedString(ThreadLocalRandom.current().nextLong(), 36);
    }

    protected static String normalizeJson(String json) {
        try {
            return Json.toJson(Json.fromJson(json, Object.class));
        } catch (RuntimeException ignored) {
            return json;
        }
    }

    /**
     * Releases the engine resources this model holds.
     *
     * <p>There is no {@code Cleaner} any more. It existed to free a {@code TornadoVMMasterPlan}
     * this class built by hand; the façade owns that lifecycle, and the session must close before
     * the model — which the engine enforces by refusing to close a model with a live session.
     */
    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        if (session != null) {
            session.close();
            session = null;
        }
        if (model != null) {
            model.close();
        }
    }
}
