using System;
using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text.Json;
using System.Threading.Tasks;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Logging;
using Volo.Abp;
using Volo.Abp.Application.Services;
using YourProjectName.SkinDiseases.Dtos;

namespace YourProjectName.SkinDiseases
{
    public class SkinDiseaseAppService : ApplicationService, ISkinDiseaseAppService
    {
        private readonly IHttpClientFactory _httpClientFactory;
        private readonly IConfiguration _configuration;
        private readonly ILogger<SkinDiseaseAppService> _logger;

        public SkinDiseaseAppService(
            IHttpClientFactory httpClientFactory,
            IConfiguration configuration,
            ILogger<SkinDiseaseAppService> logger)
        {
            _httpClientFactory = httpClientFactory;
            _configuration = configuration;
            _logger = logger;
        }

        public async Task<SkinAnalysisResultDto> AnalyzeImageAsync(AnalyzeSkinImageInputDto input)
        {
            if (input == null || input.ImageBytes == null || input.ImageBytes.Length == 0)
            {
                throw new UserFriendlyException("Please provide a valid image file.");
            }

            var baseUrl = _configuration["SkinDiseaseAiService:BaseUrl"] ?? "http://127.0.0.1:5000";
            var requestUrl = $"{baseUrl.TrimEnd('/')}/api/skin/predict";

            var client = _httpClientFactory.CreateClient("SkinDiseaseAiClient");
            var apiKey = _configuration["SkinDiseaseAiService:ApiKey"];
            if (!string.IsNullOrWhiteSpace(apiKey))
            {
                client.DefaultRequestHeaders.Remove("X-API-Key");
                client.DefaultRequestHeaders.Add("X-API-Key", apiKey);
            }
            using var formData = new MultipartFormDataContent();
            using var byteArrayContent = new ByteArrayContent(input.ImageBytes);

            byteArrayContent.Headers.ContentType = MediaTypeHeaderValue.Parse(input.ContentType ?? "image/jpeg");
            formData.Add(byteArrayContent, "file", input.FileName ?? "image.jpg");

            _logger.LogInformation("Calling Skin Disease AI service at {Url}", requestUrl);

            HttpResponseMessage response;
            try
            {
                response = await client.PostAsync(requestUrl, formData);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to connect to Skin Disease AI inference service.");
                throw new UserFriendlyException("Skin Disease AI inference service is currently unavailable. Please verify the Python service is running.");
            }

            if (!response.IsSuccessStatusCode)
            {
                var errorText = await response.Content.ReadAsStringAsync();
                _logger.LogError("AI service returned error: {StatusCode} - {Error}", response.StatusCode, errorText);
                throw new UserFriendlyException($"Skin disease analysis failed: {response.ReasonPhrase}");
            }

            var jsonStream = await response.Content.ReadAsStreamAsync();
            var options = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
            var result = await JsonSerializer.DeserializeAsync<SkinAnalysisResultDto>(jsonStream, options);

            return result ?? throw new UserFriendlyException("Failed to parse prediction result.");
        }
    }
}
