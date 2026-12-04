import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from frontend.dashboard_data import (SessionFiles, chart, clock, live_band_chart_data, live_band_chart_spec, live_chart_data, live_chart_spec, live_score_display, live_score_unavailable_reason, lower_20_score, overlap, review_range_options, score, score_band, score_band_label, suggestion_phase, transcript_score_link, sort_review_transcripts,
                                     related_suggestions, suggestion_anchors, suggestion_in_range)

ROOT=Path(__file__).resolve().parents[2]
SAMPLE=ROOT/'공유용_데이터_계약'/'examples'/'session.json'

class DashboardTests(unittest.TestCase):
    def test_review_range_options_keep_exact_boundaries_and_long_times(self):
        options = review_range_options(7_200_500)
        self.assertEqual((options[0], options[-1]), (0, 7_200_500))
        self.assertEqual(len(options), len({clock(option) for option in options}))
        self.assertEqual(clock(options[-1]), '02:00:00')
        long_options = review_range_options(90_000_000)
        self.assertLessEqual(len(long_options), 10_002)
        self.assertEqual(clock(long_options[-1]), '25:00:00')

    def test_score_band_boundaries_and_graph_color(self):
        self.assertEqual([score_band(value) for value in (None, 0, 59.9, 60, 79.9, 80, 100)],
                         ['unknown', 'red', 'red', 'yellow', 'yellow', 'green', 'green'])
        self.assertEqual(live_chart_spec(low_score=True)['layer'][2]['mark']['color'], '#c62828')
        self.assertEqual(live_chart_spec(low_score=False)['layer'][2]['mark']['color'], '#2457d6')

    def test_live_band_chart_does_not_expose_scores(self):
        self.assertEqual([score_band_label(value) for value in (None, 0, 59.9, 60, 79.9, 80, 100)],
                         ['관측 불가', '경계', '경계', '주의', '주의', '정상', '정상'])
        windows = [dict(event_id=str(i), start_ms=i*1000, end_ms=(i+1)*1000,
                        payload={'model_output': {'value': value}}, quality={'status': 'valid'})
                   for i, value in enumerate((59.9, 60, 80, None))]
        data = live_band_chart_data(windows, [], 4000)
        self.assertNotIn('value', data.columns)
        bands = data[data['kind'] == 'score']['band']
        self.assertEqual(bands.iloc[:3].tolist(), ['경계', '주의', '정상'])
        self.assertTrue(bands.isna().iloc[-1])
        self.assertNotIn("'field': 'value'", repr(live_band_chart_spec()))

    def test_live_score_reason_prioritizes_failure_and_explains_observation(self):
        rows = [{'calibration_status': 'collecting', 'reason_codes': ['eye_observation_unavailable']}]
        self.assertEqual(live_score_unavailable_reason('unavailable', True, True, rows, None, '입력 오류'), '입력 오류')
        self.assertIn('5초', live_score_unavailable_reason('running', True, True, rows, None))
        self.assertIn('정면 기준', live_score_unavailable_reason('running', True, False, rows, None))
        self.assertIn('눈 관측', live_score_unavailable_reason('running', True, False, [{'reason_codes': ['eye_observation_unavailable']}], None))
        window = {'quality': {'reason_codes': ['insufficient_observation']}}
        self.assertIn('얼굴 관측 시간', live_score_unavailable_reason('running', True, False, [], window))
        self.assertIn('꺼져', live_score_unavailable_reason('stopped', False, False, [], None))

    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.environment=patch.dict('os.environ',{'LECTURER_SESSION_DIR':self.directory.name})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_real_timestamps_and_null_at_same_time(self):
        def event(value,eid):
            return dict(event_id=eid,start_ms=180000,end_ms=190000,payload={'model_output':{'score':value}},quality={'status':'valid'})
        windows=[event(70,'a'),event(None,'b')]
        fig=chart(windows,[],7200000)
        self.assertEqual(list(fig.data[0].x),[190,190])
        self.assertEqual(list(fig.data[0].y),[70,None])
        self.assertEqual(fig.layout.xaxis.range[1],7200)

    def test_delete_removes_both_saved_record_and_recovery(self):
        files = SessionFiles(self.directory.name)
        service, sid = files.load(SAMPLE)
        files.save(service, sid)
        service.save_session(sid, files.recovery_path(sid))
        files.delete(sid)
        self.assertFalse(files.path(sid).exists())
        self.assertFalse(files.recovery_path(sid).exists())
        files.delete(sid)

    def test_failed_recovery_delete_preserves_saved_record(self):
        files = SessionFiles(self.directory.name)
        service, sid = files.load(SAMPLE)
        files.save(service, sid)
        with patch.object(files, 'clear_recovery', side_effect=PermissionError('locked')):
            with self.assertRaises(PermissionError):
                files.delete(sid)
        self.assertTrue(files.path(sid).exists())

    def test_unknown_score_is_not_zero(self):
        for value in [None,True,float('nan'),101,-1,'70']:
            self.assertIsNone(score({'payload':{'score':value},'quality':{'status':'valid'}}))

    def test_contract_model_output_value(self):
        event = {'payload': {'model_output': {'kind': 'continuous', 'value': 73.5}}, 'quality': {'status': 'valid'}}
        self.assertEqual(score(event), 73.5)

    def test_lower_score_reads_only_own_model_extension_and_preserves_missing(self):
        event = {'payload': {'model_output': {'value': 80}, 'model_extensions': {
            'position-track-gaussian': {'lower_20_mean_score': 0},
            'other-model': {'lower_20_mean_score': 99}}},
            'provenance': {'model_id': 'position-track-gaussian'}, 'quality': {'status': 'valid'}}
        self.assertEqual((score(event), lower_20_score(event)), (80, 0))
        for value in (None, True, float('nan'), -1, 101, '50'):
            event['payload']['model_extensions']['position-track-gaussian']['lower_20_mean_score'] = value
            self.assertIsNone(lower_20_score(event))
        event['payload']['model_extensions']['position-track-gaussian']['lower_20_mean_score'] = 40
        event['quality']['status'] = 'not_observable'
        self.assertIsNone(lower_20_score(event))
        event['quality']['status'] = 'valid'
        event['provenance']['model_id'] = 'missing'
        self.assertIsNone(lower_20_score(event))
        event['payload'].pop('model_extensions')
        self.assertIsNone(lower_20_score(event))

    def test_live_display_temporarily_holds_only_a_recent_valid_score(self):
        valid = {'event_id':'a','end_ms':10000,'payload':{'model_output':{'value':80}},'quality':{'status':'valid'}}
        missing = {'event_id':'b','end_ms':11000,'payload':{'model_output':None},'quality':{'status':'not_observable'}}
        opts = dict(running=True, model_enabled=True, model_status='running')
        self.assertEqual(live_score_display([valid], 11000, **opts)['state'], 'current')
        held = live_score_display([valid, missing], 12000, **opts)
        self.assertEqual((held['state'], held['value'], held['age_ms']), ('held', 80, 2000))
        self.assertEqual(live_score_display([valid, missing], 25001, **opts)['state'], 'unavailable')
        self.assertEqual(live_score_display([missing], 12000, **opts)['state'], 'unavailable')
        self.assertEqual(live_score_display([valid, missing], 12000, **{**opts, 'model_status':'unavailable'})['state'], 'unavailable')
        self.assertIsNone(score(missing))

    def test_live_chart_shows_held_card_value_as_separate_point_only(self):
        valid = dict(event_id='a', start_ms=5000, end_ms=10000,
                     payload={'model_output': {'value': 80}}, quality={'status': 'valid'})
        missing = dict(event_id='b', start_ms=6000, end_ms=11000,
                       payload={'model_output': None}, quality={'status': 'not_observable'})
        windows = [valid, missing]
        display = live_score_display(windows, 12000, running=True, model_enabled=True, model_status='running')
        data = live_chart_data(windows, [], 12000, display_score=display)
        held = data[data['kind'] == 'held'].iloc[0]
        self.assertEqual((held['time'], held['value']), (12, display['value']))
        self.assertIn('이전 점수 유지', held['text'])
        self.assertTrue(data[data['kind'] == 'score']['value'].isna().any())
        self.assertIsNone(score(missing))
        self.assertTrue(live_chart_data(windows, [], 26000, display_score=
            live_score_display(windows, 26000, running=True, model_enabled=True, model_status='running'))
            .query("kind == 'held'").empty)

    def test_live_chart_current_point_matches_card_and_uses_event_values(self):
        windows = [dict(event_id=str(i), start_ms=i*1000, end_ms=i*1000+5000,
                        payload={'model_output': {'value': value}}, quality={'status':'valid'})
                   for i, value in enumerate((100, 87, 63))]
        display = live_score_display(windows, 7000, running=True, model_enabled=True, model_status='running')
        data = live_chart_data(windows, [], 7000, display_score=display)
        self.assertEqual(data[data['kind']=='score']['value'].tolist(), [100, 87, 63])
        self.assertEqual(data[data['kind']=='current']['value'].tolist(), [display['value']])

    def test_live_chart_extends_latest_observation_to_current_time(self):
        windows = [dict(event_id='a', start_ms=0, end_ms=5000,
                        payload={'model_output': {'value': 82}}, quality={'status':'valid'})]
        display = live_score_display(windows, 7000, running=True, model_enabled=True, model_status='running')
        data = live_chart_data(windows, [], 7000, display_score=display)
        live = data[data['kind'] == 'live'].iloc[0]
        self.assertEqual((live['time'], live['end'], live['value']), (5, 7, 82))
        self.assertEqual(windows[0]['end_ms'], 5000)

    def test_live_chart_orders_final_scores_by_window_end(self):
        windows = [dict(event_id='a', start_ms=0, end_ms=10000,
                        payload={'model_output': {'value': 100}}, quality={'status':'valid'}),
                   dict(event_id='b', start_ms=5000, end_ms=6000,
                        payload={'model_output': {'value': 75}}, quality={'status':'valid'})]
        data = live_chart_data(windows, [], 10000)
        self.assertEqual(data[data['kind']=='score']['value'].tolist(), [75, 100])

    def test_chart_uses_contract_output_over_legacy_scores(self):
        event = dict(event_id='a', start_ms=0, end_ms=5000,
                     payload={'score': 12, 'model_output': {'value': 84}},
                     quality={'status': 'valid'})
        self.assertEqual(score(event), 84)
        self.assertEqual(chart([event], [], 5000).data[0].y[0], 84)
        points = live_chart_data([event], [], 5000)
        self.assertEqual(points.loc[points['kind'] == 'score', 'value'].iloc[0], 84)
        event['payload']['model_output'] = None
        self.assertIsNone(score(event))

    def test_transcript_uses_completed_score_without_crossing_missing_or_future_windows(self):
        def window(end, value):
            return {'start_ms': max(0, end - 10000), 'end_ms': end,
                    'payload': {'model_output': {'value': value} if value is not None else None},
                    'quality': {'status': 'valid' if value is not None else 'not_observable'}}
        windows = [window(10000, 80), window(12000, 70), window(14000, None), window(16000, 60)]
        link = transcript_score_link({'end_ms': 13000}, windows)
        self.assertEqual((link['value'], link['delta']), (70, -10))
        link = transcript_score_link({'end_ms': 15000}, windows)
        self.assertIsNone(link['value'])
        self.assertEqual(link['reason'], '점수 보류')
        self.assertIsNone(transcript_score_link({'end_ms': 16000}, windows)['delta'])
        self.assertEqual(transcript_score_link({'end_ms': 22000}, windows)['reason'], '최근 점수 구간 없음')
        self.assertEqual(transcript_score_link({'end_ms': 9000}, windows)['reason'], '점수 구간 대기')

    def test_review_transcript_sort_keeps_missing_scores_last_and_breaks_ties_by_time(self):
        def transcript(eid, end):
            return {'event_id': eid, 'start_ms': end - 1000, 'end_ms': end}
        def window(end, value):
            return {'start_ms': end - 1000, 'end_ms': end,
                    'payload': {'model_output': {'value': value}},
                    'quality': {'status': 'valid' if value is not None else 'not_observable'}}
        transcripts = [transcript('missing', 25000), transcript('high', 15000),
                       transcript('zero', 5000), transcript('equal', 35000)]
        original = transcripts.copy()
        windows = [window(5000, 0), window(15000, 80), window(25000, None), window(35000, 80)]
        def ids(order):
            return [event['event_id'] for event, _ in sort_review_transcripts(transcripts, windows, order)]
        self.assertEqual(ids('시간순'), ['zero', 'high', 'missing', 'equal'])
        self.assertEqual(ids('최신순'), ['equal', 'missing', 'high', 'zero'])
        self.assertEqual(ids('평균점수 오름차순'), ['zero', 'high', 'equal', 'missing'])
        self.assertEqual(ids('평균점수 내림차순'), ['high', 'equal', 'zero', 'missing'])
        self.assertEqual(transcripts, original)

    def test_lower_score_sort_uses_linked_window_and_keeps_missing_last(self):
        transcripts = [{'event_id': str(i), 'start_ms': end-1000, 'end_ms': end}
                       for i, end in enumerate((5000, 10000, 15000, 20000))]
        windows = [{'start_ms': t['start_ms'], 'end_ms': t['end_ms'],
                    'payload': {'model_output': {'value': 90-i*10},
                                'model_extensions': {'model': {'lower_20_mean_score': lower}}},
                    'provenance': {'model_id': 'model'}, 'quality': {'status': 'valid'}}
                   for i, (t, lower) in enumerate(zip(transcripts, (30, 0, None, 30)))]
        def ids(order):
            return [event['event_id'] for event, _ in sort_review_transcripts(transcripts, windows, order)]
        self.assertEqual(ids('하위점수 오름차순'), ['1', '0', '3', '2'])
        self.assertEqual(ids('하위점수 내림차순'), ['0', '3', '1', '2'])
        self.assertEqual(transcript_score_link(transcripts[0], windows)['lower_20'], 30)
        windows[0]['quality']['status'] = 'not_observable'
        self.assertIsNone(transcript_score_link(transcripts[0], windows)['lower_20'])

    def test_chart_does_not_join_missing_interval(self):
        def event(start, end, eid):
            return dict(event_id=eid, start_ms=start, end_ms=end, payload={'model_output': {'value': 80}}, quality={'status': 'valid'})
        fig = chart([event(0, 1000, 'a'), event(3000, 4000, 'b')], [], 4000)
        self.assertEqual(list(fig.data[0].y), [80, None, 80])

    def test_live_chart_preserves_gaps_and_merges_unobservable_intervals(self):
        def event(start, end, value, eid):
            return dict(event_id=eid, start_ms=start, end_ms=end,
                        payload={'model_output': {'value': value}}, quality={'status': 'valid'})
        windows = [event(0, 1000, 80, 'a'), event(3000, 5000, None, 'b'),
                   event(4000, 6000, None, 'c'), event(6000, 7000, 70, 'd')]
        notes = [{'start_ms': 3500, 'payload': {'text': '확인할 내용'}}]
        data = live_chart_data(windows, notes, 7200000)
        points = data[data['kind'] == 'score']
        self.assertEqual(points['time'].tolist(), [1, 3, 5, 6, 7])
        self.assertEqual(points['value'].notna().tolist(), [True, False, False, False, True])
        intervals = data[data['kind'] == 'unobservable']
        self.assertEqual(list(zip(intervals['time'], intervals['end'])), [(3, 6)])
        self.assertEqual(data[data['kind'] == 'bound']['time'].tolist(), [0, 7200])
        self.assertEqual(data[data['kind'] == 'note']['text'].tolist(), ['확인할 내용'])
        self.assertEqual(len(chart(windows, notes, 7200000).layout.shapes), 1)

    def test_live_chart_clips_range_without_changing_records(self):
        windows = [dict(event_id='a', start_ms=0, end_ms=10000,
                        payload={'model_output': None}, quality={'status': 'not_observable'}),
                   dict(event_id='b', start_ms=5000, end_ms=15000,
                        payload={'model_output': {'value': 80}}, quality={'status': 'valid'})]
        data = live_chart_data(windows, [], 20000, start_ms=8000)
        self.assertEqual(data[data['kind'] == 'bound']['time'].tolist(), [8, 20])
        missing = data[data['kind'] == 'unobservable'].iloc[0]
        self.assertEqual((missing['time'], missing['end']), (8, 10))
        self.assertEqual(windows[0]['start_ms'], 0)

    def test_overlap_includes_crossing_transcript(self):
        self.assertTrue(overlap({'start_ms':100,'end_ms':500},200,300))
        self.assertFalse(overlap({'start_ms':100,'end_ms':200},200,300))

    def test_suggestion_is_linked_by_evidence_across_timeline_and_phases(self):
        transcript = {'event_id': 'transcript', 'start_ms': 100, 'end_ms': 200}
        live = {'event_id': 'suggestion', 'start_ms': 300, 'end_ms': 400,
                'created_ms': 410, 'created_at_utc': None,
                'payload': {'evidence_event_ids': ['transcript']}}
        post = dict(live, created_ms=None, created_at_utc='2026-01-01T00:00:00Z')
        self.assertEqual(suggestion_phase(live), '수업 중 제안')
        self.assertEqual(suggestion_phase(post), '수업 후 제안')
        self.assertEqual(related_suggestions(transcript, [live]), [live])
        self.assertTrue(suggestion_in_range(live, 100, 200, [transcript]))
        self.assertFalse(suggestion_in_range(live, 100, 200, []))
        self.assertTrue(suggestion_in_range(live, 300, 400, []))

    def test_suggestion_with_multiple_evidence_transcripts_is_shown_once_at_arrival(self):
        transcripts = [
            {'event_id':'first','start_ms':0,'end_ms':1000},
            {'event_id':'second','start_ms':1000,'end_ms':2000},
            {'event_id':'third','start_ms':2000,'end_ms':3000},
        ]
        live = {'event_id':'live','start_ms':0,'end_ms':3000,'created_ms':2500,
                'payload':{'evidence_event_ids':['first','second','third']}}
        post = {'event_id':'post','start_ms':0,'end_ms':3000,'created_ms':None,
                'payload':{'evidence_event_ids':['first','second','third']}}
        anchored = suggestion_anchors(transcripts,[live,post])
        self.assertEqual([event['event_id'] for event in anchored['first']], ['post'])
        self.assertEqual([event['event_id'] for event in anchored['second']], ['live'])
        self.assertEqual(anchored['third'], [])
        self.assertEqual(sum(len(events) for events in anchored.values()), 2)

    def test_edit_save_reload_and_notes_do_not_duplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            files=SessionFiles(directory)
            service,sid=files.load(SAMPLE)
            original=service.get_dashboard_snapshot(sid)['transcripts'][0]
            payload=dict(original['payload'],text='수정한 문장',revision=original['payload']['revision']+1,is_edited=True,replaces_event_id=original['event_id'])
            event=service.make_event(sid,'transcript_edited',payload,original['start_ms'],original['end_ms'],'ui')
            service.receive_event(event)
            note=service.make_event(sid,'note_created',{'text':'새 메모','linked_event_ids':[]},1000,1000,'ui')
            service.receive_event(note)
            before=len(service.get_dashboard_snapshot(sid)['notes'])
            files.save(service,sid)
            service,sid=files.load(files.path(sid))
            files.save(service,sid)
            service,sid=files.load(files.path(sid))
            snapshot=service.get_dashboard_snapshot(sid)
            self.assertEqual(snapshot['transcripts'][0]['payload']['text'],'수정한 문장')
            self.assertEqual(len(snapshot['notes']),before)
            self.assertEqual(len(files.list()),1)

    def test_path_cannot_escape_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                SessionFiles(directory).path('../../elsewhere')

    def test_live_ui_uses_shared_snapshot(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as directory, patch.dict('os.environ', {'LECTURER_SESSION_DIR': directory}):
            service,sid=SessionFiles(directory).load(SAMPLE)
            class FakeLive:
                def __init__(self):
                    self.service=service
                    self.sid=sid
                    self.running=False
                    self.video_enabled=False
                    self.model_enabled=False
                    self.calibration_requests=0
                def has_started(self): return True
                def is_running(self): return self.running
                def snapshot(self): return None,None,False
                def transcription_error(self): return None
                def checkpoint_status(self): return None
                def diagnostics(self):
                    return {'stt': {'dropped_chunks': 0, 'input_overflows': 1, 'discontinuities': 0,
                                    'lag_ms_latest': 54, 'queue_size': 0, 'rtf': 0.3},
                            'video_result_age_ms': None}
                def developer_preview_enabled(self): return False
                def calibration_state(self): return {'status':'collecting','progress':0.5,'last_reason_code':None}
                def request_head_calibration(self): self.calibration_requests+=1
            app=AppTest.from_file(str(ROOT/'frontend'/'app.py'),default_timeout=20)
            app.session_state['live']=FakeLive()
            app.session_state['page']='라이브 세션'
            app.session_state['saved_sid']=sid
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(next(m for m in app.metric if m.label=='최근 평균 관찰 점수').value,'측정 불가')
            self.assertTrue(any('수업 종료 · 진행 시간' in caption.value for caption in app.caption))
            elements=list(app)
            score_index=next(i for i, element in enumerate(elements) if element.type=='metric' and element.label=='최근 평균 관찰 점수')
            timeline_index=next(i for i, element in enumerate(elements) if element.type=='subheader' and '공통 타임라인' in element.value)
            note_index=next(i for i, element in enumerate(elements) if element.type=='subheader' and element.value=='교수자 메모')
            transcript_index=next(i for i, element in enumerate(elements) if element.type=='subheader' and element.value=='실시간 전사 · 분석 상태')
            self.assertLess(timeline_index, score_index)
            self.assertLess(score_index, note_index)
            self.assertLess(note_index, transcript_index)
            app.chat_input(key='live-note-text').set_value('라이브 메모').run()
            self.assertFalse(app.exception)
            self.assertTrue(any(e['payload']['text']=='라이브 메모' for e in service.get_dashboard_snapshot(sid)['notes']))
            app.session_state['live'].running=True
            app.run()
            self.assertFalse(app.exception)
            elements=list(app)
            stop_index=next(i for i, element in enumerate(elements) if element.type=='button' and element.label=='수업 종료')
            warning_index=next(i for i, element in enumerate(elements) if element.type=='warning' and '음성 입력 누락 가능' in element.value)
            self.assertLess(stop_index, warning_index)
            self.assertTrue(any('점수 상태:' in c.value for c in app.caption))
            app.session_state['live'].video_enabled=True
            app.session_state['live'].model_enabled=True
            app.run()
            self.assertTrue(any('정면 기준 수집 중' in c.value for c in app.caption))
            next(b for b in app.button if b.label=='정면 기준 재보정').click().run()
            self.assertEqual(app.session_state['live'].calibration_requests, 1)

    def test_review_sort_selection_orders_filtered_transcripts(self):
        from streamlit.testing.v1 import AppTest
        service, sid = SessionFiles('.').load(SAMPLE)
        snapshot = service.get_dashboard_snapshot(sid)
        base = snapshot['transcripts'][0]
        ids = ['11111111-1111-4111-8111-111111111111',
               '22222222-2222-4222-8222-222222222222',
               '33333333-3333-4333-8333-333333333333']
        snapshot['transcripts'] = [dict(base, event_id=eid, start_ms=end-1000, end_ms=end,
                                        payload={**base['payload'], 'text': text})
                                   for eid, end, text in zip(ids, (10000, 20000, 30000),
                                                             ('선택 낮음', '선택 높음', '점수 없음'))]
        snapshot['engagement_windows'] = [
            {'event_id': 'score-low', 'start_ms': 9000, 'end_ms': 10000,
             'payload': {'model_output': {'value': 20}, 'model_extensions': {'model': {'lower_20_mean_score': 10}}},
             'provenance': {'model_id': 'model'}, 'quality': {'status': 'valid'}},
            {'event_id': 'score-high', 'start_ms': 19000, 'end_ms': 20000,
             'payload': {'model_output': {'value': 90}, 'model_extensions': {'model': {'lower_20_mean_score': 40}}},
             'provenance': {'model_id': 'model'}, 'quality': {'status': 'valid'}}]
        app = AppTest.from_file(str(ROOT/'frontend'/'app.py'), default_timeout=20)
        app.session_state['page'] = '사후 검토'
        app.session_state['review'] = (service, sid)
        def displayed_ids():
            return [next(eid for eid in ids if item.proto.id.endswith(eid)) for item in app
                    if item.type == 'flex_container' and '-review-transcript-' in item.proto.id]
        with patch.object(service, 'get_dashboard_snapshot', return_value=snapshot):
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(displayed_ids(), ids)
            selector = app.selectbox(key=f'transcript-sort-{sid}')
            selector.select('평균점수 내림차순').run()
            self.assertFalse(app.exception)
            self.assertEqual(displayed_ids(), [ids[1], ids[0], ids[2]])
            self.assertTrue(any(item.value == '### 평균 90.0점' for item in app.markdown))
            selector.select('하위점수 오름차순').run()
            self.assertEqual(displayed_ids(), [ids[0], ids[1], ids[2]])
            self.assertTrue(any(item.value == '### 하위 20% 10.0점' for item in app.markdown))
            self.assertTrue(any(item.value == '**하위 20% 점수 없음**' for item in app.markdown))
            self.assertTrue(any(item.value == '평균: 20.0점' for item in app.caption))
            selector.select('하위점수 내림차순').run()
            self.assertEqual(displayed_ids(), [ids[1], ids[0], ids[2]])
            self.assertTrue(any(item.value == '### 하위 20% 40.0점' for item in app.markdown))
            app.text_input(key=f'search-{sid}').set_value('선택').run()
            self.assertEqual(displayed_ids(), [ids[1], ids[0]])
            app.selectbox(key=f'transcript-sort-{sid}').select('최신순').run()
            self.assertEqual(displayed_ids(), [ids[1], ids[0]])
            self.assertEqual([event['event_id'] for event in snapshot['transcripts']], ids)

    def test_empty_and_sample_ui(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/'frontend'/'app.py'),default_timeout=20).run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label=='사후 검토').click().run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label=='공통 계약 예제로 확인').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value,'점수 없음')
        selector=next(item for item in app.select_slider if item.label=='검토 구간')
        self.assertEqual(selector.options[0], '00:00:00')
        self.assertTrue(all(':' in option for option in selector.options))
        selector.set_range(10_000,20_000).run()
        self.assertFalse(app.exception)
        sid=app.session_state['review'][1]
        self.assertEqual(app.session_state[f'range-{sid}'], (10_000,20_000))
        next(b for b in app.button if b.label=='선택 해제 · 전체 보기').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(tuple(app.select_slider[0].value), (0,60_000))
        self.assertFalse(any(e.label=='구간별 점수 · 전사 수정 · 연결된 제안' for e in app.expander))
        self.assertTrue(any(e.label=='전사 수정' for e in app.expander))
        self.assertTrue(any(item.type=='flex_container' and '-review-transcript-' in item.proto.id
                            for item in app))
        self.assertTrue(any('라이선스 비교 예시' in item.value and '관련 강의 자료의 비교 구간' in item.value
                            for item in app.markdown))
        app.text_input[0].set_value('없는문장검색어').run()
        self.assertFalse(app.exception)

    def test_can_prepare_audio_without_video_window(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/'frontend'/'app.py'),default_timeout=20).run()
        next(c for c in app.checkbox if c.label=='영상 분석 사용').uncheck().run()
        next(c for c in app.checkbox if c.label=='실시간 음성 전사 사용').check().run()
        next(s for s in app.selectbox if s.label=='음성 입력 방식').select('microphone').run()
        next(t for t in app.text_input if t.label=='수업 제목').set_value('음성 수업').run()
        next(c for c in app.checkbox if c.label.startswith('수업 영상·음성')).check().run()
        next(c for c in app.checkbox if c.label.startswith('전사·메모')).check().run()
        self.assertFalse(app.exception)
        self.assertFalse(next(b for b in app.button if b.label=='세션 시작').disabled)

    def test_window_selection_survives_changing_window_title_and_refresh(self):
        from streamlit.testing.v1 import AppTest
        # 운영체제 판정을 이 화면의 namespace에서만 모의한다. 전역 sys.platform을 바꾸지 않는다.
        with patch('video_recognition.integrated_analysis.list_windows') as list_windows:
            list_windows.side_effect = [[(1, '수업 창'), (2, '다른 창')],
                                        [(2, '다른 창'), (1, '수업 창 새 제목')],
                                        [(2, '다른 창')]]
            script=(ROOT/'frontend'/'app.py').read_text(encoding='utf-8')
            script=script.replace('import sys', "import sys as _real_sys\nfrom types import SimpleNamespace\nsys = SimpleNamespace(platform='win32', path=_real_sys.path)")
            app=AppTest.from_string(script,default_timeout=20).run()
            selector=next(s for s in app.selectbox if s.label=='분석할 수업 창')
            selector.select('수업 창').run()
            self.assertFalse(app.exception)
            self.assertEqual(next(s for s in app.selectbox if s.label=='분석할 수업 창').value, 1)
            self.assertTrue(any('창 선택됨' in item.value for item in app.markdown))
            next(b for b in app.button if b.label=='창 목록 새로고침').click().run()
            self.assertEqual(next(s for s in app.selectbox if s.label=='분석할 수업 창').value, 1)
            next(b for b in app.button if b.label=='창 목록 새로고침').click().run()
            self.assertIsNone(next(s for s in app.selectbox if s.label=='분석할 수업 창').value)

    def test_personal_api_selection_requires_key(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/'frontend'/'app.py'),default_timeout=20).run()
        next(s for s in app.selectbox if s.label=='문장 작성 방식').select('OpenAI').run()
        self.assertFalse(app.exception)
        self.assertTrue(any('API 키와 모델 ID' in warning.value for warning in app.warning))
        key=next(t for t in app.text_input if t.label=='개인 API 키')
        key.set_value('test-only-key').run()
        self.assertFalse(app.exception)
        self.assertFalse(any('API 키와 모델 ID' in warning.value for warning in app.warning))

if __name__=='__main__':
    unittest.main()
