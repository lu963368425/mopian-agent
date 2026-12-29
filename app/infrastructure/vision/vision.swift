import Foundation
import Vision
import CoreImage

// 前景分离与分类独立运行。任意一项失败时，调用方仍可利用另一项的结果。
let args = CommandLine.arguments
// 一次进程处理本轮候选。文字仅用于提炼文案结构，不写入商品方案。
func analyzeSample(_ path: String, _ base: VNFeaturePrintObservation?) -> [String: Any] {
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path), options: [:])
    var stats: [String: Any] = [:]
    if let base {
        let feature = VNGenerateImageFeaturePrintRequest()
        if (try? handler.perform([feature])) != nil, let item = feature.results?.first as? VNFeaturePrintObservation {
            var distance: Float = 0
            if (try? item.computeDistance(&distance, to: base)) != nil && distance.isFinite {
                stats["distance"] = distance
            }
        }
    }
    let text = VNRecognizeTextRequest()
    text.recognitionLevel = .accurate
    text.recognitionLanguages = ["en-US", "zh-Hans"]
    text.minimumTextHeight = 0.026
    if (try? handler.perform([text])) != nil {
        stats["lines"] = (text.results ?? []).prefix(18).compactMap { observation -> String? in
            guard let line = observation.topCandidates(1).first, line.confidence > 0.45 else { return nil }
            return String(line.string.prefix(100))
        }
    }
    let saliency = VNGenerateAttentionBasedSaliencyImageRequest()
    if (try? handler.perform([saliency])) != nil, let rect = saliency.results?.first?.salientObjects?.first?.boundingBox {
        stats["box"] = [rect.midX, rect.midY, rect.width, rect.height]
    }
    return stats
}

// 包装文字识别与主体分离解耦，中文优先和英文分别读取，避免自动纠错改写商品术语。
if args.count == 3 && args[1] == "--package" {
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: args[2]), options: [:])
    var lines = [String]()
    for langs in [["zh-Hans", "en-US"], ["en-US"]] {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.recognitionLanguages = langs
        req.usesLanguageCorrection = false
        req.minimumTextHeight = 0.012
        if (try? handler.perform([req])) != nil {
            for obs in (req.results ?? []).prefix(30) {
                if let text = obs.topCandidates(1).first, text.confidence >= 0.5 {
                    lines.append(String(text.string.prefix(96)))
                }
            }
        }
    }
    FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: lines))
    exit(0)
}

// 单独导出固定版本的特征，Python 端校验长度、归一化并隔离不同版本。
if args.count == 3 && args[1] == "--embed" {
    if #available(macOS 14.0, *) {
        let handler = VNImageRequestHandler(url: URL(fileURLWithPath: args[2]), options: [:])
        let request = VNGenerateImageFeaturePrintRequest()
        request.revision = VNGenerateImageFeaturePrintRequestRevision2
        try? handler.perform([request])
        if let row = request.results?.first as? VNFeaturePrintObservation,
           row.elementType == .float, row.data.count == row.elementCount * MemoryLayout<Float>.size {
            FileHandle.standardOutput.write(row.data)
            exit(0)
        }
    }
    exit(1)
}

if args.count >= 4 && args[1] == "--study" {
    let origin = VNImageRequestHandler(url: URL(fileURLWithPath: args[2]), options: [:])
    let feature = VNGenerateImageFeaturePrintRequest()
    try? origin.perform([feature])
    let base = feature.results?.first as? VNFeaturePrintObservation
    let rows = args.dropFirst(3).map { path in
        autoreleasepool { analyzeSample(path, base) }
    }
    FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: rows))
    exit(0)
}
guard args.count == 3 else { exit(2) }
let input = URL(fileURLWithPath: args[1])
let handler = VNImageRequestHandler(url: input, options: [:])
let categories = VNClassifyImageRequest()
var result: [String: Float] = [:]
do {
    try handler.perform([categories])
    for label in (categories.results ?? []).prefix(12) {
        result[label.identifier] = label.confidence
    }
} catch {
    fputs("Vision classification failed: \(error)\n", stderr)
}
if #available(macOS 14.0, *), args[2] != "-" {
    do {
        let segment = VNGenerateForegroundInstanceMaskRequest()
        try handler.perform([segment])
        if let observation = segment.results?.first, !observation.allInstances.isEmpty {
            let buffer = try observation.generateScaledMaskForImage(
                forInstances: observation.allInstances, from: handler)
            let mask = CIImage(cvPixelBuffer: buffer)
            try CIContext().writePNGRepresentation(
                of: mask, to: URL(fileURLWithPath: args[2]),
                format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
        }
    } catch {
        fputs("Vision mask failed: \(error)\n", stderr)
    }
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: result))
