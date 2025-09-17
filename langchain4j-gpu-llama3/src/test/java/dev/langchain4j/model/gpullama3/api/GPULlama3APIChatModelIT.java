package dev.langchain4j.model.gpullama3.api;

import com.github.tomakehurst.wiremock.WireMockServer;
import com.github.tomakehurst.wiremock.client.WireMock;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import org.junit.jupiter.api.*;

import java.util.List;

import static com.github.tomakehurst.wiremock.client.WireMock.*;
import static org.assertj.core.api.Assertions.*;

public class GPULlama3APIChatModelIT {

    private WireMockServer wireMockServer;
    private GPULlama3APIChatModel chatModel;

    @BeforeEach
    void setUp() {
        wireMockServer = new WireMockServer(8089);
        wireMockServer.start();
        WireMock.configureFor("localhost", 8089);

        chatModel = GPULlama3APIChatModel.builder()
                .baseUrl("http://localhost:8089")
                .temperature(0.7)
                .topP(0.9)
                .maxTokens(150)
                .build();
    }

    @AfterEach
    void tearDown() {
        if (wireMockServer != null) {
            wireMockServer.stop();
        }
    }

    @Test
    void should_generate_response() {
        // Given
        String expectedResponse = "The capital of Germany is Berlin.";

        stubFor(post(urlEqualTo("/chat"))
                .withHeader("Content-Type", equalTo("application/json"))
                .withRequestBody(containing("What is the capital of Germany?"))
                .willReturn(aResponse()
                        .withStatus(200)
                        .withHeader("Content-Type", "application/json")
                        .withBody("{\"response\":\"" + expectedResponse + "\"}")));

        UserMessage userMessage = UserMessage.from("What is the capital of Germany?");

        // When
        ChatResponse response = chatModel.chat(userMessage);

        // Then
        assertThat(response).isNotNull();
        assertThat(response.aiMessage()).isNotNull();
        assertThat(response.aiMessage().text()).isEqualTo(expectedResponse);
        assertThat(response.aiMessage().toolExecutionRequests()).isEmpty();

        // Verify the request was made correctly
        verify(postRequestedFor(urlEqualTo("/chat"))
                .withHeader("Content-Type", equalTo("application/json"))
                .withRequestBody(containing("\"message\":\"What is the capital of Germany?\"")));
    }



}
