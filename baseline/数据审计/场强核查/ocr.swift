import Foundation
import Vision
import AppKit
let list = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8).split(separator: "\n")
for path in list {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    do {
        let handler = VNImageRequestHandler(url: URL(fileURLWithPath: String(path)))
        try handler.perform([request])
        let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        let data = try JSONSerialization.data(withJSONObject: ["file":String(path), "text":lines])
        print(String(data:data, encoding:.utf8)!)
        fflush(stdout)
    } catch { print("{\"error\":\"OCR failed\"}") }
}
