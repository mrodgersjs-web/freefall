import Foundation
import FreefallClient
import Testing
@testable import FreefallApp
@testable import FreefallCore

/// Follow-up to the #435 port: a mode change reconnects Live, and if the
/// brain then fails to start, Live must turn off and close the mic instead of
/// staying on and showing Listening with audio going nowhere.
@MainActor
@Test func liveTurnsOffWhenTheBrainFailsToStartOnReconnect() {
    let state = onboardingState()
    state.autoStartBrain = true
    state.brainURL = "ws://127.0.0.1:8765/v1/session"
    var starts = 0
    state.ensureBrain = { _, done in
        starts += 1
        done(.failed("The brain could not start."))
    }
    state.mode = .background
    state.session = ClientSession(config: SessionConfig())  // an open session, as when Live is on
    state.live = true
    state.consent = Disclosure.Consent(accepted: Set(state.recipients(includeLive: true)))  // Live's company accepted
    state.overlay.model.set(state: .listening)

    state.mode = .guide  // closes the session and reconnects because Live is on

    #expect(starts == 1)
    #expect(state.status == .unreachable("The brain could not start."))
    #expect(!state.live && state.liveDetail == nil)
    #expect(state.overlay.model.state != .listening)
}

/// Without Live the same failure leaves Live off and only reports the brain.
@MainActor
@Test func aFailedBrainStartWithoutLiveChangesNoLiveState() {
    let state = onboardingState()
    state.autoStartBrain = true
    state.brainURL = "ws://127.0.0.1:8765/v1/session"
    state.ensureBrain = { _, done in done(.failed("The brain could not start.")) }
    state.connect()
    #expect(state.status == .unreachable("The brain could not start.") && !state.live)
}

/// A mode change must replace the session it closed, not only when Live is
/// on: a Background/Drive toggle otherwise leaves "Not connected" until the
/// next request or a relaunch (public #1359).
@MainActor @Test func aModeChangeWithAnOpenSessionReconnectsWithoutLive() {
    let state = onboardingState()
    state.brainURL = "ws://10.0.0.9:8765/v1/session"  // not local: openSession is immediate
    state.consent = Disclosure.Consent(accepted: Set(state.recipients(includeLive: false)))
    state.mode = .background
    state.session = ClientSession(config: SessionConfig())  // an open session, no Live

    state.mode = .drive

    #expect(state.session != nil)  // replaced, not left closed
}

/// An Ask queued in Dry run must not auto-run after a switch to Drive: the
/// pending entry carries the mode it was submitted under, and a mismatched
/// session returns it to the Ask field to be resubmitted deliberately
/// (#1837 review).
@MainActor @Test func aQueuedAskFromAnotherModeReturnsToTheDraft() {
    let state = onboardingState()
    state.provider = "Local"
    state.model = "qwen2.5vl:7b"
    state.consent = Disclosure.Consent(accepted: Set(state.recipients(includeLive: false)))
    state.driveConsent = true
    state.mode = .dryRun
    state.pendingText = [PendingText(text: "open Notes", mode: state.effectiveMode.rawValue)]

    state.mode = .drive  // the switch before the session opened
    let s = ClientSession(config: SessionConfig())
    state.session = s
    state.status = .connecting
    state.wire(s)
    s.events.connected(SessionCreated(session: "s1"))

    #expect(state.draft == "open Notes")  // editable again, not sent under Drive
    #expect(state.pendingText.isEmpty)

    // Resubmitted under Drive, the next session sends it.
    state.pendingText = [PendingText(text: state.draft, mode: state.effectiveMode.rawValue)]
    state.draft = ""
    let s2 = ClientSession(config: SessionConfig())
    state.session = s2
    state.wire(s2)
    s2.events.connected(SessionCreated(session: "s2"))
    #expect(state.pendingText.isEmpty && state.draft.isEmpty)
}
