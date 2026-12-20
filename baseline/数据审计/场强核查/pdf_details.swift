import Foundation
import PDFKit
let d = PDFDocument(url: URL(fileURLWithPath: "数据审计/场强核查/HAROGIC官方说明.pdf"))!
for i in 95...99 { print("PAGE \(i+1)\n\(d.page(at:i)?.string ?? "")") }
