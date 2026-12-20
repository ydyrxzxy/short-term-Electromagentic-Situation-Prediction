import Foundation
import PDFKit
let document = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1]))!
for index in 0..<document.pageCount {
  let text = document.page(at: index)?.string ?? ""
  if text.contains("prof") || text.contains("ScaleToV") || text.contains("天线") || text.contains("序列化") {
    print("PAGE \(index+1)\n\(text)")
  }
}
