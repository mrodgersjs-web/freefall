import AppKit
import CoreGraphics
import Foundation
import SwiftUI
import Testing

@testable import FreefallClient
import FreefallCore

/// The confirmation pill never says yes on its own: Now has no Return shortcut,
/// ignores the first 0.5 s, ignores input Freefall posted (tagged, or while
/// the executor acts), and every approval is logged with its source. No
/// event is posted: CGEvents are built only to read their fields.
@Suite struct ConfirmPillTests {
    final class Box: @unchecked Sendable {
        var t = 100.0
        var injected: String?
        var answers: [(String, Bool)] = []
        var log: [String] = []
    }

    func model() -> (BuddyModel, Box) {
        let m = BuddyModel()
        let b = Box()
        m.clock = { b.t }
        m.injectedReason = { b.injected }
        m.onConfirm = { id, ok in b.answers.append((id, ok)) }
        m.onLog = { b.log.append($0) }
        m.requestConfirm(id: "c1", summary: "Press Send", countdown: 10)
        return (m, b)
    }

    @Test func nowIgnoresTheFirstHalfSecond() {
        let (m, b) = model()
        b.t = 100.4
        m.answerConfirm(true, source: .click)
        #expect(m.confirm != nil && b.answers.isEmpty)  // still waiting for the user
        #expect(b.log == ["confirmation c1: approval by click ignored: it came less than 0.5 s after the pill appeared"])
        b.t = 100.6
        m.answerConfirm(true, source: .click)
        #expect(m.confirm == nil && b.answers.count == 1 && b.answers[0] == ("c1", true))
    }

    @Test func inputFreefallPostedNeverApproves() {
        for reason in ["the event was posted by Freefall", "Freefall was posting input"] {
            let (m, b) = model()
            b.t = 105
            b.injected = reason
            for source in [BuddyModel.ConfirmSource.click, .key, .accessibility, .program] {
                m.answerConfirm(true, source: source)
            }
            #expect(m.confirm != nil && b.answers.isEmpty)
            #expect(b.log.count == 4 && b.log.allSatisfy { $0.hasSuffix("ignored: \(reason)") })
            // A "no" always counts, whatever sent it.
            m.answerConfirm(false, source: .key)
            #expect(m.confirm == nil && b.answers.count == 1 && b.answers[0] == ("c1", false))
        }
    }

    @Test func everyApprovalIsLoggedWithItsSource() {
        for (source, words) in [(BuddyModel.ConfirmSource.click, "click"), (.key, "key"),
                                (.accessibility, "accessibility action")] {
            let (m, b) = model()
            b.t = 101
            m.answerConfirm(true, source: source)
            #expect(b.log == ["confirmation c1 approved (\(words))"])
            #expect(b.answers.count == 1 && b.answers[0].1)
        }
        // A cancel is not an approval: nothing to log.
        let (m, b) = model()
        m.answerConfirm(false)
        #expect(b.log.isEmpty)
    }

    /// Return still on its way from the agent's typed line must not press Now:
    /// the pill has Esc for Cancel and no default action. (Read from the
    /// source: SwiftUI does not expose a view's shortcuts.)
    @Test func nowHasNoReturnShortcut() throws {
        let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources/FreefallClient/UI/BuddyViews.swift")
        let source = try String(contentsOf: file, encoding: .utf8)
        let start = try #require(source.range(of: "public struct ConfirmPill: View {"))
        let end = try #require(source.range(of: "struct PillTextButton", range: start.upperBound..<source.endIndex))
        let pill = String(source[start.lowerBound..<end.lowerBound])
        #expect(!pill.contains(".defaultAction"))
        #expect(pill.contains(".keyboardShortcut(.cancelAction)"))
    }

    // MARK: Freefall's own input

    @Test func theExecutorMarksTheTimeItActs() {
        let tracker = InjectedInput()
        var t = 50.0
        tracker.clock = { t }
        #expect(!tracker.posting)
        tracker.begin()
        #expect(tracker.posting)
        tracker.begin()
        tracker.end()
        #expect(tracker.posting)  // the outer one still runs
        tracker.end()
        t += InjectedInput.grace / 2
        #expect(tracker.posting)  // events still in flight
        t += InjectedInput.grace
        #expect(!tracker.posting)
    }

    @Test func anExecutedLineCountsAsPosting() {
        let tracker = InjectedInput()
        var t = 50.0
        tracker.clock = { t }
        let e = Executor(mode: .drive, poster: RecordingPoster())
        e.injected = tracker
        _ = e.execute(.press(keys: ["return"]), mapping: nil)
        #expect(tracker.posting)
        t += 1
        #expect(!tracker.posting)
    }

    @Test func ourTagIsRecognised() throws {
        let tagged = try #require(CGEvent(keyboardEventSource: nil, virtualKey: 36, keyDown: true))
        tagged.setIntegerValueField(.eventSourceUserData, value: Freefall.eventTag)
        let plain = try #require(CGEvent(keyboardEventSource: nil, virtualKey: 36, keyDown: true))
        #expect(InjectedInput.isOurs(tagged))
        #expect(!InjectedInput.isOurs(plain))
        #expect(!InjectedInput.isOurs(nil))
    }

    @Test func theOverlayDropsKeysAndClicksFreefallPosted() throws {
        let key = try #require(CGEvent(keyboardEventSource: nil, virtualKey: 36, keyDown: true))
        let click = try #require(CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown,
                                         mouseCursorPosition: CGPoint(x: 10, y: 10), mouseButton: .left))
        for (type, event) in [(NSEvent.EventType.keyDown, key), (.leftMouseDown, click)] {
            #expect(!OverlayPanel.dropsInjected(type, event), "a user's \(type) goes through")
            event.setIntegerValueField(.eventSourceUserData, value: Freefall.eventTag)
            #expect(OverlayPanel.dropsInjected(type, event), "Freefall's own \(type) is dropped")
        }
        for type in [NSEvent.EventType.keyUp, .leftMouseUp, .rightMouseDown, .otherMouseUp, .flagsChanged] {
            #expect(OverlayPanel.dropsInjected(type, key))
        }
    }

    // MARK: "Show the buddy" off still shows confirmations

    @MainActor
    private func placeTip(_ model: BuddyModel, at point: CGPoint) {
        model.followPointer = false
        model.fly(to: point)
        model.advance(pointer: point, now: BuddyModel.now + 5)
    }

    @MainActor
    private func offscreenOverlay(model: BuddyModel, origin: CGPoint, size: CGSize) -> (OverlayPanel, NSHostingView<OverlayRootView>) {
        let panel = OverlayPanel(frame: CGRect(origin: origin, size: size), displayID: 1)
        let host = NSHostingView(rootView: OverlayRootView(model: model, origin: origin, size: size))
        host.frame = CGRect(origin: .zero, size: size)
        panel.contentView = host
        return (panel, host)
    }

    @MainActor
    private func settle(_ views: [NSView], until ready: () -> Bool) async -> Bool {
        for _ in 0..<100 {
            views.forEach { $0.layoutSubtreeIfNeeded() }
            if ready() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return ready()
    }

    @MainActor
    @Test func confirmPillShowsAndReportsFrameWhenBuddyIsHidden() async throws {
        _ = NSApplication.shared
        let (m, b) = model()
        m.answerConfirm(false)  // start with no pending confirmation
        m.visible = false
        m.set(state: .working, text: "Working")
        placeTip(m, at: CGPoint(x: 500, y: 400))

        let (panel, host) = offscreenOverlay(model: m, origin: .zero, size: CGSize(width: 1440, height: 900))
        defer { panel.orderOut(nil) }

        // Buddy hidden and no confirm: label pill stays unmounted and pillRect stays nil.
        for _ in 0..<5 {
            host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(m.pillRect == nil)

        // Pending confirmation mounts ConfirmPill even while "Show the buddy" is off.
        m.requestConfirm(id: "c2", summary: "Quit Safari", countdown: 10)
        #expect(await settle([host]) { m.pillRect != nil })
        let rect = try #require(m.pillRect)
        #expect(rect.width > 50 && rect.height >= 30)
        let expectedCenter = CGPoint(
            x: 500 + Theme.Buddy.tipToCenter.width,
            y: 400 + Theme.Buddy.tipToCenter.height + Theme.Buddy.pillGap + 15
        )
        #expect(abs(rect.midX - expectedCenter.x) < 10 && abs(rect.midY - expectedCenter.y) < 10)

        // Approving transitions state to .working ("Working"), yet LabelPill stays hidden and pillRect clears.
        b.t = 105
        m.answerConfirm(true, source: .click)
        #expect(m.confirm == nil && m.state == .working)
        #expect(await settle([host]) { m.pillRect == nil })

        // Cancelling a confirmation while hidden also unmounts ConfirmPill and clears pillRect.
        m.requestConfirm(id: "c3", summary: "Close window", countdown: 10)
        #expect(await settle([host]) { m.pillRect != nil })
        m.answerConfirm(false)
        #expect(m.confirm == nil)
        #expect(await settle([host]) { m.pillRect == nil })

        // Turning "Show the buddy" off mid-confirmation keeps ConfirmPill up until answered.
        m.visible = true
        m.requestConfirm(id: "c3b", summary: "Quit Safari", countdown: 10)
        #expect(await settle([host]) { m.pillRect != nil })
        m.visible = false
        for _ in 0..<5 {
            host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(m.pillRect != nil)
        m.answerConfirm(false)
        #expect(await settle([host]) { m.pillRect == nil })
    }

    @MainActor
    @Test func confirmPillOnSecondDisplayReportsGlobalFrameWhenBuddyIsHidden() async throws {
        _ = NSApplication.shared
        let m = BuddyModel()
        m.visible = false
        placeTip(m, at: CGPoint(x: 2000, y: 400))

        let (panel1, host1) = offscreenOverlay(model: m, origin: .zero, size: CGSize(width: 1440, height: 900))
        let (panel2, host2) = offscreenOverlay(model: m, origin: CGPoint(x: 1440, y: 0), size: CGSize(width: 1440, height: 900))
        defer {
            panel1.orderOut(nil)
            panel2.orderOut(nil)
        }

        m.requestConfirm(id: "c4", summary: "Delete file", countdown: 10)
        #expect(await settle([host1, host2]) { m.pillRect != nil })
        let rect = try #require(m.pillRect)
        #expect(rect.minX >= 1440 && rect.width > 50 && rect.height >= 30)
        #expect(abs(rect.midX - (2000 + Theme.Buddy.tipToCenter.width)) < 10)

        m.answerConfirm(false)
        #expect(await settle([host1, host2]) { m.pillRect == nil })
    }

    @MainActor
    @Test func hiddenBuddyConfirmationEnablesMouseEventsOverPillAndRestoresClickThrough() async throws {
        _ = NSApplication.shared
        let m = BuddyModel()
        m.visible = false
        m.set(state: .working, text: "Working")
        placeTip(m, at: CGPoint(x: 500, y: 400))

        let controller = OverlayController(model: m)
        let (panel, host) = offscreenOverlay(model: m, origin: .zero, size: CGSize(width: 1440, height: 900))
        controller.panels = [panel]
        defer {
            OwnWindows.setTakingClicks([])
            panel.orderOut(nil)
        }

        // Hidden without a confirmation: panel stays click-through.
        for _ in 0..<5 {
            host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(10))
        }
        controller.step(pointer: CGPoint(x: 513, y: 450))
        #expect(m.pillRect == nil)
        #expect(panel.ignoresMouseEvents)
        #expect(OwnWindows.snapshot().takingClicks.isEmpty)

        // Pending confirmation: click-through outside the pill, interactive over it.
        m.requestConfirm(id: "c5", summary: "Press Send", countdown: 10)
        #expect(await settle([host]) { m.pillRect != nil })
        let rect = try #require(m.pillRect)
        controller.step(pointer: CGPoint(x: 10, y: 10))
        #expect(panel.ignoresMouseEvents)
        #expect(!OwnWindows.snapshot().takingClicks.isEmpty)

        let overPill = CGPoint(x: rect.midX, y: rect.midY)
        controller.step(pointer: overPill)
        #expect(!panel.ignoresMouseEvents)

        // Dismissed while buddy stays hidden: pill clears and panel returns to click-through.
        m.answerConfirm(false)
        #expect(await settle([host]) { m.pillRect == nil })
        controller.step(pointer: overPill)
        #expect(panel.ignoresMouseEvents)
        #expect(OwnWindows.snapshot().takingClicks.isEmpty)
    }
}
