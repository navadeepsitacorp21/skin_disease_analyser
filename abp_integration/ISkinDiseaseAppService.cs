using System.Threading.Tasks;
using Volo.Abp.Application.Services;
using YourProjectName.SkinDiseases.Dtos;

namespace YourProjectName.SkinDiseases
{
    public interface ISkinDiseaseAppService : IApplicationService
    {
        Task<SkinAnalysisResultDto> AnalyzeImageAsync(AnalyzeSkinImageInputDto input);
    }
}
