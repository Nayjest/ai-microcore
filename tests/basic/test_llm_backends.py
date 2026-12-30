from microcore import ApiType


def test_in():  # test str in SafeStrEnum for python < 3.12
    assert "openai" in ApiType


def test_atlascloud_platform():
    from microcore import ApiPlatform
    from microcore.llm_backends import platform_by_api_base

    platform = ApiPlatform.ATLASCLOUD
    assert platform == "atlascloud"
    assert platform.api_type() == ApiType.OPENAI
    assert platform.default_api_base() == "https://api.atlascloud.ai/v1"
    assert ApiPlatform.label_for(platform) == "Atlas Cloud"
    assert platform_by_api_base("https://api.atlascloud.ai/v1") == (ApiType.OPENAI, platform)
