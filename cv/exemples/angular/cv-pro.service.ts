import { HttpClient, HttpHeaders } from '@angular/common/http';
import { Injectable } from '@angular/core';
import { Observable } from 'rxjs';
import { environment } from '../environments/environment';
// Adapte l'import : ton service d'authentification qui détient le token reçu de Spring.
import { AuthService } from './auth.service';

export interface CvProResult {
  filename: string;
  pdf_filename: string;
  company: string;
  role: string;
  status: string;             // « ok » ou « needs_review »
  page_count: number | null;
  docx_base64: string | null;
  pdf_base64: string | null;
  validation: unknown;
  notes: string[];
  error: string | null;
}

export interface GenerateOptions {
  jobDescription?: string;
  company?: string;
  maxPages?: number;          // 1 à 5 ; absent = automatique
  anonymize?: boolean;
}

/**
 * Appelle le service Python (Railway) en lui présentant le token Spring.
 * environment.cvProUrl = 'https://cv-pro-production.up.railway.app' (https obligatoire).
 */
@Injectable({ providedIn: 'root' })
export class CvProService {
  private readonly base = environment.cvProUrl;

  constructor(private http: HttpClient, private auth: AuthService) {}

  // Le token n'est joint QU'À cette URL : ne l'ajoute pas via un intercepteur global
  // qui l'enverrait à n'importe quel domaine.
  private headers(): HttpHeaders {
    return new HttpHeaders({ Authorization: `Bearer ${this.auth.getToken()}` });
  }

  generate(cvs: File[], template: File, targetRole: string, opts: GenerateOptions = {}): Observable<CvProResult> {
    const form = new FormData();
    cvs.forEach(f => form.append('cvs', f));
    form.append('template', template);
    form.append('target_role', targetRole);
    form.append('job_description', opts.jobDescription ?? '');
    form.append('company', opts.company ?? '');
    form.append('anonymize', String(!!opts.anonymize));
    if (opts.maxPages) form.append('max_pages', String(opts.maxPages));
    // Ne pas fixer Content-Type : le navigateur ajoute lui-même le « boundary » du multipart.
    return this.http.post<CvProResult>(`${this.base}/api/generate`, form, { headers: this.headers() });
  }

  sampleTemplate(): Observable<Blob> {
    return this.http.get(`${this.base}/api/sample-template`, { headers: this.headers(), responseType: 'blob' });
  }

  usage(): Observable<unknown> {
    return this.http.get(`${this.base}/api/usage`, { headers: this.headers() });
  }

  /** Transforme le base64 renvoyé par l'API en fichier téléchargeable. */
  static download(base64: string, filename: string, mime: string): void {
    const bytes = Uint8Array.from(atob(base64), c => c.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([bytes], { type: mime }));
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }
}

/* Exemple d'utilisation dans un composant :
 *
 * this.cvPro.generate([cvFile], templateFile, 'Data Engineer', { jobDescription, anonymize: false })
 *   .subscribe({
 *     next: r => CvProService.download(r.docx_base64!, r.filename,
 *       'application/vnd.openxmlformats-officedocument.wordprocessingml.document'),
 *     error: e => {
 *       if (e.status === 401) this.auth.logout();   // token expiré ou invalide
 *       else this.message = e.error?.detail ?? 'Erreur de génération';
 *     },
 *   });
 */
