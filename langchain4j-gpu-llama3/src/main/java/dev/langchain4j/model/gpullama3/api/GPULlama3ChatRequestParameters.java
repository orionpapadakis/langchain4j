package dev.langchain4j.model.gpullama3.api;

import dev.langchain4j.model.chat.request.ChatRequestParameters;
import dev.langchain4j.model.chat.request.DefaultChatRequestParameters;
import java.util.Objects;

import static dev.langchain4j.internal.Utils.getOrDefault;

public class GPULlama3ChatRequestParameters extends DefaultChatRequestParameters {

    public static final GPULlama3ChatRequestParameters EMPTY =
            GPULlama3ChatRequestParameters.builder().build();

    private final Long seed;

    private GPULlama3ChatRequestParameters(Builder builder) {
        super(builder);
        this.seed = builder.seed;
    }

    public Long seed() {
        return seed;
    }

    @Override
    public boolean equals(Object o) {
        if (o == null || getClass() != o.getClass()) return false;
        if (!super.equals(o)) return false;
        GPULlama3ChatRequestParameters that = (GPULlama3ChatRequestParameters) o;
        return Objects.equals(seed, that.seed);
    }

    @Override
    public int hashCode() {
        return Objects.hash(super.hashCode(), seed);
    }

    @Override
    public GPULlama3ChatRequestParameters overrideWith(ChatRequestParameters that) {
        return GPULlama3ChatRequestParameters.builder()
                .overrideWith(this)
                .overrideWith(that)
                .build();
    }

    public static Builder builder() {
        return new Builder();
    }

    public static class Builder extends DefaultChatRequestParameters.Builder<Builder> {
        private Long seed;

        @Override
        public Builder overrideWith(ChatRequestParameters parameters) {
            super.overrideWith(parameters);
            if (parameters instanceof GPULlama3ChatRequestParameters gpuParams) {
                seed(getOrDefault(gpuParams.seed, seed));
            }
            return this;
        }

        public Builder seed(Long seed) {
            this.seed = seed;
            return this;
        }

        @Override
        public GPULlama3ChatRequestParameters build() {
            return new GPULlama3ChatRequestParameters(this);
        }
    }
}