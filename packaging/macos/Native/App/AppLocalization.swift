import Foundation

enum AppLocalization {
  static func locale(for selection: String) -> Locale {
    switch selection {
    case "en": Locale(identifier: "en")
    case "ko": Locale(identifier: "ko")
    case "zh_CN": Locale(identifier: "zh-Hans")
    case "zh_TW": Locale(identifier: "zh-Hant")
    default: .autoupdatingCurrent
    }
  }

  static func bundle(for locale: Locale, in resources: Bundle = .main) -> Bundle {
    let supported = ["en", "ko", "zh-Hans", "zh-Hant"]
    let language =
      Bundle.preferredLocalizations(
        from: supported, forPreferences: [locale.identifier]
      ).first ?? "en"
    return resources.url(forResource: language, withExtension: "lproj")
      .flatMap(Bundle.init(url:)) ?? resources
  }
}
