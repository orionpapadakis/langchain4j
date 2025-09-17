package dev.langchain4j.model.gpullama3.api;

import com.github.tomakehurst.wiremock.WireMockServer;
import com.github.tomakehurst.wiremock.client.WireMock;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.concurrent.CompletableFuture;

import static java.util.concurrent.TimeUnit.SECONDS;
import static org.assertj.core.api.Assertions.assertThat;

public class GPULlama3APIStreamingChatModelIT {

    private WireMockServer wireMockServer;
    private GPULlama3APIStreamingChatModel streamingModel;

//    StreamingChatModel model = GPULlama3APIStreamingChatModel.builder()
//            .baseUrl("https://localhost:8080/v1")
//            .build();

    @BeforeEach
    void setUp() {
        wireMockServer = new WireMockServer(8088);
        wireMockServer.start();
        WireMock.configureFor("localhost", 8088);

        streamingModel = GPULlama3APIStreamingChatModel.builder()
                .baseUrl("http://localhost:8088")
                .temperature(0.7)
                .topP(0.9)
                .maxTokens(150)
                .returnThinking(false)
                .build();
    }

    @AfterEach
    void tearDown() {
        if (wireMockServer != null) {
            wireMockServer.stop();
        }
    }

    /*@Test
    void should_stream_answer_and_return_response() throws Exception {
        CompletableFuture<ChatResponse> futureResponse = new CompletableFuture<>();

        ChatRequest request = ChatRequest.builder()
                .messages(UserMessage.from("who are you?"))
                .build();

        StringBuilder answerBuilder = new StringBuilder();

        model.chat(request, new StreamingChatResponseHandler() {

            @Override
            public void onPartialResponse(String partialResponse) {
                //System.out.print(partialResponse);
                answerBuilder.append(partialResponse);
            }

            @Override
            public void onCompleteResponse(ChatResponse completeResponse) {
                futureResponse.complete(completeResponse);
            }

            @Override
            public void onError(Throwable error) {
                futureResponse.completeExceptionally(error);
            }
        });

        ChatResponse response = futureResponse.get(30, SECONDS);
        String streamedAnswer = answerBuilder.toString();

        assertThat(streamedAnswer).isNotBlank();

        AiMessage aiMessage = response.aiMessage();
        assertThat(aiMessage.text()).isEqualTo(streamedAnswer);
    }*/
}
