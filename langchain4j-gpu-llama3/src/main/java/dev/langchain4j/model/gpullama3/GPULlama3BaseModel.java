package dev.langchain4j.model.gpullama3;

import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.model.chat.request.ChatRequest;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;
import org.beehive.gpullama3.api.GenerationEvent;
import org.beehive.gpullama3.api.GenerationRequest;
import org.beehive.gpullama3.api.GenerationResult;
import org.beehive.gpullama3.api.GenerationSession;
import org.beehive.gpullama3.api.LocalModel;
import org.beehive.gpullama3.api.LocalModels;
import org.beehive.gpullama3.api.ModelOptions;
import org.beehive.gpullama3.api.TextGenerationModel;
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

    /**
     * Loads the engine model this instance generates through.
     *
     * @param modelPath the GGUF file
     * @param temperature sampling temperature
     * @param topP nucleus sampling parameter
     * @param seed sampling seed
     * @param maxTokens the context length, and the default generation budget
     * @param onGPU whether to run on an accelerator; the backend follows the installed SDK
     */
    public void init(Path modelPath, Double temperature, Double topP, Integer seed, Integer maxTokens, Boolean onGPU) {
        this.maxTokens = maxTokens;
        this.temperature = temperature;
        this.topP = topP;
        this.seed = seed;

        // The engine decides host versus device from the backend, and CPU is a real choice rather
        // than a fallback. Anything non-CPU means the accelerator path.
        ModelOptions options = ModelOptions.builder()
                .contextLength(maxTokens)
                .backend(
                        onGPU
                                ? org.beehive.gpullama3.runtime.backend.BackendId.CUDA
                                : org.beehive.gpullama3.runtime.backend.BackendId.CPU)
                .build();
        try {
            this.model = LocalModels.load(modelPath, options);
        } catch (IOException e) {
            throw new RuntimeException("Failed to load model from " + modelPath, e);
        }
    }

    /**
     * The loaded engine model.
     *
     * @return the model, or {@code null} before {@link #init} has run
     */
    public LocalModel getModel() {
        return model;
    }

    /**
     * Generates a chat response.
     *
     * @param request the request, whose messages are the whole conversation
     * @return the engine's result for this request
     * @param onEvent receives one ordered event per emitted completion token — its id and the text
     *                it completed — or {@code null} for a non-streaming call
     */
    public GenerationResult modelResponse(ChatRequest request, Consumer<GenerationEvent> onEvent) {
        List<ToolSpecification> tools = request.toolSpecifications();

        GenerationRequest.Builder builder = GenerationRequest.builder()
                .messages(GPULlama3Conversions.toEngineMessages(request.messages()))
                .maxNewTokens(maxTokens)
                .temperature(temperature.floatValue())
                .topP(topP.floatValue());
        if (seed != null) {
            builder.seed(seed);
        }
        if (!tools.isEmpty()) {
            builder.tools(GPULlama3Conversions.toEngineTools(tools));
        }
        if (onEvent != null) {
            builder.onEvent(onEvent);
        }

        GenerationSession session = session();
        // LangChain4j's ChatModel is stateless: the caller owns the conversation and sends the
        // whole of it on every request. The session retains its own history too, so without this
        // each request would append the whole conversation again to the previous one and the
        // context would grow without bound across calls.
        session.reset();
        return session.generate(builder.build());
    }

    private synchronized GenerationSession session() {
        if (session == null) {
            session = ((TextGenerationModel) model).newSession();
        }
        return session;
    }

    /**
     * A fresh identifier for a tool call the model requested.
     *
     * @return the identifier
     */
    protected static String generateCallId() {
        return GPULlama3Conversions.generateCallId();
    }

    /**
     * Normalizes tool-call argument JSON so equivalent spellings compare equal.
     *
     * @param json the arguments as the model emitted them
     * @return the normalized form
     */
    protected static String normalizeJson(String json) {
        return GPULlama3Conversions.normalizeJson(json);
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
