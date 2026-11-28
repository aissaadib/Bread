from __future__ import annotations

import sqlite3
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS = sorted((ROOT / "src-tauri" / "migrations").glob("*.sql"))


def migrate(connection: sqlite3.Connection) -> None:
    for script in MIGRATIONS:
        connection.executescript(script.read_text(encoding="utf-8"))


class DatabaseSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.database_path = ROOT / ".test-output" / "bread-test.sqlite3"
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path.unlink(missing_ok=True)
        self.connection = sqlite3.connect(self.database_path)
        self.connection.execute("PRAGMA foreign_keys=ON")
        migrate(self.connection)

    def tearDown(self) -> None:
        self.connection.close()
        self.database_path.unlink(missing_ok=True)

    def _source(self, path: str = "C:/capture.mp4") -> int:
        return self.connection.execute(
            "INSERT INTO sources(path,name,duration_ms,size_bytes,modified_unix_ms) VALUES(?,?,?,?,?)",
            (path, "capture.mp4", 600_000, 1_000_000, 1),
        ).lastrowid

    def test_all_migrations_apply_and_report_current_version(self):
        self.assertEqual(self.connection.execute("PRAGMA user_version").fetchone()[0], 10)

    def test_reel_metadata_migrates_an_existing_database_without_losing_clips(self):
        """Upgrade a v9 database in place, exactly as Bread does on launch."""
        path = ROOT / ".test-output" / "bread-migration-v9.sqlite3"
        path.unlink(missing_ok=True)
        connection = sqlite3.connect(path)
        try:
            for script in MIGRATIONS:
                if script.name.startswith("010"):
                    break
                connection.executescript(script.read_text(encoding="utf-8"))
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 9)
            connection.execute(
                "INSERT INTO sources(path,name,duration_ms,size_bytes,modified_unix_ms) "
                "VALUES('C:/old.mp4','old.mp4',90000,10,1)"
            )
            connection.execute(
                "INSERT INTO jobs(id,source_id,status,stage,analysis_version,config_json) "
                "VALUES('old-job',1,'completed','completed','0.5.0','{}')"
            )
            connection.execute(
                "INSERT INTO clip_exports(id,batch_id,job_id,source_path,title,start_ms,end_ms,"
                "peak_ms,aspect,mode,crop_x,crop_y,output_path,status,stage,progress) "
                "VALUES('old-clip','b','old-job','C:/old.mp4','Old clip',0,30000,5000,"
                "'vertical','crop',0.5,0.5,'C:/out/clip_001.mp4','completed','completed',100)"
            )

            render_script = next(s for s in MIGRATIONS if s.name.startswith("010"))
            connection.executescript(render_script.read_text(encoding="utf-8"))

            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 10)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM clip_exports").fetchone()[0], 1)
            row = connection.execute(
                "SELECT title,status,output_path,smart_reframe,caption_style,framing_mode,"
                "framing_faces,captions_rendered,final_duration_ms FROM clip_exports WHERE id='old-clip'"
            ).fetchone()
            self.assertEqual(row, ("Old clip", "completed", "C:/out/clip_001.mp4",
                                   1, "bold", None, 0, 0, None))
        finally:
            connection.close()
            path.unlink(missing_ok=True)

    def _completed_export(self, export_id: str = "export-1") -> str:
        source_id = self._source()
        self.connection.execute(
            "INSERT INTO jobs(id,source_id,status,stage,analysis_version,config_json) VALUES(?,?,?,?,?,?)",
            (f"job-{export_id}", source_id, "completed", "completed", "0.5.0", "{}"),
        )
        self.connection.execute(
            "INSERT INTO clip_exports(id,batch_id,job_id,source_path,title,start_ms,end_ms,peak_ms,"
            "aspect,mode,crop_x,crop_y,output_path,status,stage,progress) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (export_id, "batch-1", f"job-{export_id}", "C:/media/capture.mp4", "Clip",
             0, 30_000, 5_000, "vertical", "crop", 0.5, 0.5,
             "C:/Downloads/Bread Shorts/Capture/clip_001.mp4", "completed", "completed", 100),
        )
        return export_id

    def test_youtube_ledger_rejects_a_second_upload_for_one_clip(self):
        export_id = self._completed_export()
        insert = (
            "INSERT INTO youtube_uploads(id,export_id,file_path,title,privacy,state,stage,progress) "
            "VALUES(?,?,?,?,?,?,?,?)"
        )
        self.connection.execute(insert, ("yt-1", export_id,
                                         "C:/Downloads/Bread Shorts/Capture/clip_001.mp4",
                                         "A clip", "unlisted", "draft", "draft", 0))
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute(insert, ("yt-2", export_id,
                                             "C:/Downloads/Bread Shorts/Capture/clip_001.mp4",
                                             "Another clip", "unlisted", "draft", "draft", 0))

    def test_youtube_ledger_validates_privacy_and_state(self):
        export_id = self._completed_export("export-2")
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute(
                "INSERT INTO youtube_uploads(id,export_id,file_path,title,privacy) VALUES(?,?,?,?,?)",
                ("yt-bad-privacy", export_id, "C:/clip.mp4", "Clip", "everyone"),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute(
                "INSERT INTO youtube_uploads(id,export_id,file_path,title,state) VALUES(?,?,?,?,?)",
                ("yt-bad-state", export_id, "C:/clip.mp4", "Clip", "almost-done"),
            )

    def test_removing_a_local_file_keeps_the_clip_history(self):
        export_id = self._completed_export("export-3")
        self.connection.execute(
            "INSERT INTO youtube_uploads(id,export_id,file_path,title,state,video_id,video_url,"
            "processed_at) VALUES(?,?,?,?,?,?,?,?)",
            ("yt-done", export_id, "C:/Downloads/Bread Shorts/Capture/clip_001.mp4", "Clip",
             "succeeded", "abc123", "https://www.youtube.com/watch?v=abc123",
             "2026-01-01T00:00:00.000Z"),
        )
        self.connection.execute(
            "UPDATE clip_exports SET local_deleted_at='2026-01-02T00:00:00.000Z' WHERE id=?",
            (export_id,),
        )
        self.connection.commit()
        kept = self.connection.execute(
            "SELECT e.title,e.start_ms,e.end_ms,u.video_id,u.video_url,e.local_deleted_at "
            "FROM clip_exports e JOIN youtube_uploads u ON u.export_id=e.id WHERE e.id=?",
            (export_id,),
        ).fetchone()
        self.assertEqual(kept[0], "Clip")
        self.assertEqual((kept[1], kept[2]), (0, 30_000))
        self.assertEqual(kept[3], "abc123")
        self.assertIn("youtube.com/watch?v=abc123", kept[4])
        self.assertIsNotNone(kept[5])

    def test_auto_jobs_record_the_pipeline_outputs(self):
        source_id = self._source()
        self.connection.execute(
            "INSERT INTO auto_jobs(id,url,canonical_url,title,status,stage,progress,source_id,"
            "analysis_job_id,export_batch_id,output_dir) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            ("auto-1", "https://example.com/watch?v=1", "https://example.com/watch?v=1",
             "Streamer Highlights", "completed", "completed", 100, source_id,
             "job-1", "batch-1", "C:/Users/me/Downloads/Bread Shorts/Streamer Highlights"),
        )
        self.connection.commit()
        row = self.connection.execute(
            "SELECT title,status,output_dir,source_id FROM auto_jobs WHERE id='auto-1'").fetchone()
        self.assertEqual(row, ("Streamer Highlights", "completed",
                               "C:/Users/me/Downloads/Bread Shorts/Streamer Highlights", source_id))

    def test_existing_analysis_rows_are_preserved_and_marked_legacy(self):
        source_id = self._source()
        self.connection.execute(
            "INSERT INTO jobs(id,source_id,status,stage,analysis_version,config_json) VALUES(?,?,?,?,?,?)",
            ("legacy-job", source_id, "completed", "completed", "0.4.0", "{}"),
        )
        self.connection.execute(
            "INSERT INTO candidates(job_id,start_ms,peak_ms,end_ms,score,signals_json,evidence_json,explanation,title,title_source,clip_path) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            ("legacy-job", 0, 2_000, 12_000, 72, '["audio_anomaly"]', "[]", "Audio anomaly",
             "Audio spike", "evidence_fallback", "C:/Downloads/capture/01 - Audio spike.mp4"),
        )
        self.connection.commit()
        engine = self.connection.execute(
            "SELECT analysis_engine FROM jobs WHERE id='legacy-job'").fetchone()[0]
        self.assertEqual(engine, "bread-legacy")
        row = self.connection.execute(
            "SELECT c.peak_ms,c.score,c.title FROM jobs j JOIN candidates c ON c.job_id=j.id "
            "WHERE j.id='legacy-job'").fetchone()
        self.assertEqual(row, (2_000, 72, "Audio spike"))

    def test_clipsai_jobs_store_engine_transcript_segmentation_and_meta(self):
        source_id = self._source()
        self.connection.execute(
            "INSERT INTO jobs(id,source_id,status,stage,analysis_version,config_json,"
            "analysis_engine,analysis_model,transcript_json,segmentation_json,analysis_meta_json) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            ("clips-job", source_id, "completed", "completed", "0.5.0-clipsai", "{}",
             "clipsai", "faster-whisper-base.en",
             '[{"start_seconds":0.0,"end_seconds":2.0,"text":"hello"}]',
             '{"engine":"clipsai","sentences":[]}',
             '{"engine":"clipsai","device":"cpu"}'),
        )
        self.connection.execute(
            "INSERT INTO candidates(job_id,start_ms,peak_ms,end_ms,score,signals_json,evidence_json,"
            "explanation,title,title_source,clip_path,origin,boundary_source,segment_text,"
            "sentence_count,speech_coverage) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("clips-job", 0, 1_000, 8_000, 80, '["clipsai_topic_segment"]', "[]",
             "ClipsAI topic segment", "Hello", "transcript", None, "clipsai", "clipsai",
             "hello", 1, 0.5),
        )
        self.connection.commit()
        stored = self.connection.execute(
            "SELECT analysis_engine,analysis_model,transcript_json,segmentation_json,analysis_meta_json "
            "FROM jobs WHERE id='clips-job'").fetchone()
        self.assertEqual(stored[0], "clipsai")
        self.assertEqual(stored[1], "faster-whisper-base.en")
        self.assertIn("hello", stored[2])
        self.assertIn("clipsai", stored[3])
        self.assertIn("cpu", stored[4])
        candidate = self.connection.execute(
            "SELECT origin,boundary_source,segment_text,sentence_count,speech_coverage "
            "FROM candidates WHERE job_id='clips-job'").fetchone()
        self.assertEqual(candidate, ("clipsai", "clipsai", "hello", 1, 0.5))

    def test_legacy_tables_are_retained_for_existing_data(self):
        tables = {row[0] for row in self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"sources", "jobs", "candidates", "clip_exports", "publications",
                         "source_downloads", "app_settings", "ai_assessments",
                         "auto_jobs", "youtube_account", "youtube_uploads"} <= tables)


if __name__ == "__main__":
    unittest.main()
