using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace YourProjectName.SkinDiseases.Dtos
{
    public class AnalyzeSkinImageInputDto
    {
        public byte[] ImageBytes { get; set; } = default!;
        public string FileName { get; set; } = "skin_image.jpg";
        public string ContentType { get; set; } = "image/jpeg";
    }

    public class SkinDiseaseClassDto
    {
        [JsonPropertyName("class_name")]
        public string ClassName { get; set; } = string.Empty;

        [JsonPropertyName("probability")]
        public double Probability { get; set; }

        [JsonPropertyName("percentage")]
        public string Percentage { get; set; } = string.Empty;
    }

    public class DifferentialDiagnosisItemDto
    {
        [JsonPropertyName("rank")]
        public int Rank { get; set; }

        [JsonPropertyName("condition")]
        public string Condition { get; set; } = string.Empty;

        [JsonPropertyName("probability")]
        public double Probability { get; set; }

        [JsonPropertyName("percentage")]
        public string Percentage { get; set; } = string.Empty;
    }

    public class ImageQualityReportDto
    {
        [JsonPropertyName("is_acceptable")]
        public bool IsAcceptable { get; set; }

        [JsonPropertyName("width")]
        public int Width { get; set; }

        [JsonPropertyName("height")]
        public int Height { get; set; }

        [JsonPropertyName("sharpness_score")]
        public double SharpnessScore { get; set; }

        [JsonPropertyName("sharpness_rating")]
        public string SharpnessRating { get; set; } = string.Empty;

        [JsonPropertyName("mean_luminance")]
        public double MeanLuminance { get; set; }

        [JsonPropertyName("lighting_rating")]
        public string LightingRating { get; set; } = string.Empty;

        [JsonPropertyName("skin_presence_pct")]
        public double SkinPresencePct { get; set; }

        [JsonPropertyName("skin_detected")]
        public bool SkinDetected { get; set; }

        [JsonPropertyName("warnings")]
        public List<string> Warnings { get; set; } = new();
    }

    public class SkinAnalysisResultDto
    {
        [JsonPropertyName("predicted_disease")]
        public string PredictedDisease { get; set; } = string.Empty;

        [JsonPropertyName("confidence")]
        public double Confidence { get; set; }

        [JsonPropertyName("confidence_percentage")]
        public string ConfidencePercentage { get; set; } = string.Empty;

        [JsonPropertyName("confidence_status")]
        public string ConfidenceStatus { get; set; } = string.Empty; // High Certainty, Moderate Certainty, Low Certainty

        [JsonPropertyName("urgency")]
        public string Urgency { get; set; } = string.Empty; // Routine, Moderate, High

        [JsonPropertyName("description")]
        public string Description { get; set; } = string.Empty;

        [JsonPropertyName("clinical_guidance")]
        public string ClinicalGuidance { get; set; } = string.Empty;

        [JsonPropertyName("disclaimer")]
        public string Disclaimer { get; set; } = string.Empty;

        [JsonPropertyName("is_ambiguous_differential")]
        public bool IsAmbiguousDifferential { get; set; }

        [JsonPropertyName("image_quality")]
        public ImageQualityReportDto? ImageQuality { get; set; }

        [JsonPropertyName("differential_diagnosis")]
        public List<DifferentialDiagnosisItemDto> DifferentialDiagnosis { get; set; } = new();

        [JsonPropertyName("safety_advisories")]
        public List<string> SafetyAdvisories { get; set; } = new();

        [JsonPropertyName("all_predictions")]
        public List<SkinDiseaseClassDto> AllPredictions { get; set; } = new();
    }
}
