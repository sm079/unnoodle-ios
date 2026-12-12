// swift-tools-version: 6.0

import PackageDescription

let package = Package(
  name: "GenLab",
  platforms: [
    .iOS(.v17),
    .macOS(.v14),
  ],
  products: [
    // xtool expects exactly one library product: the app.
    .library(name: "GenLab", targets: ["GenLab"])
  ],
  dependencies: [
    // Pinned by revision: ccv (pulled in by s4nnc) uses unsafeFlags, which SwiftPM
    // only accepts from revision- or branch-pinned dependencies.
    .package(
      url: "https://github.com/liuliu/s4nnc.git",
      revision: "9c912b34f8242deeccd5d78fe28a140c0137b2ff")
  ],
  targets: [
    .target(
      name: "GenLab",
      dependencies: [
        .product(name: "NNC", package: "s4nnc")
      ],
      resources: [.copy("Resources/EditExamples"), .copy("Resources/Fonts"), .copy("Resources/Workflows")],
      swiftSettings: [.swiftLanguageMode(.v5)]
    )
  ]
)
