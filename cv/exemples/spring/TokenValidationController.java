package com.exemple.api.auth;   // adapte le package

import java.util.List;
import java.util.Map;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.GrantedAuthority;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * Uniquement pour le mode « introspect » (AUTH_MODE=introspect côté service Python).
 * Le service Python appelle GET /api/auth/validate avec « Authorization: Bearer <token> ».
 * Ton filtre Spring Security existant valide déjà le token : si l'appel arrive ici, il est valide.
 * Un token invalide reçoit 401 du filtre, avant ce contrôleur.
 *
 * Dans ta configuration de sécurité, laisse cette route AUTHENTIFIÉE (ne la mets pas en permitAll).
 * Inutile en mode « jwt » : le service Python vérifie alors la signature lui-même.
 */
@RestController
@RequestMapping("/api/auth")
public class TokenValidationController {

    @GetMapping("/validate")
    public Map<String, Object> validate(Authentication authentication) {
        List<String> roles = authentication.getAuthorities().stream()
                .map(GrantedAuthority::getAuthority)
                .toList();
        return Map.of("id", authentication.getName(), "roles", roles);
    }
}
